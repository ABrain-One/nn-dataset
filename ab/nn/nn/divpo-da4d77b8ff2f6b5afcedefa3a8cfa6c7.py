import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        hidden_dim = int(out_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=kernel_size, padding=padding, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.relu = nn.ReLU6(inplace=True)
        self.conv2 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.se(x)
        return x

    def fuse_conv_bn(self):
        # Fuse conv and bn for checkpointing
        fusedconv = (
            nn.Conv2d(
                self.conv1.in_channels,
                self.conv2.out_channels,
                kernel_size=self.conv1.kernel_size,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                bias=True,
            ).requires_grad_(False)
        )
        # Prepare filters
        ft1 = self.conv1.weight[:, 0, :, :]
        w1 = self.bn1.weight.reshape(-1) * (self.conv1.stride[0] - 1) / 2.0
        g1 = self.bn1.weight.reshape(-1) * self.bn1.eps
        m1 = -self.bn1.running_mean.reshape(-1) * self.bn1.weight.reshape(-1) * (self.conv1.stride[0] - 1) / 2.0
        # Apply filters
        conv1w = torch.cat([
            ft1 * (w1 + 1) / (g1 + 1) + m1,
            ft1 * (w1 + 1) / (g1 + 1) - m1,
        ], 0)
        conv1w = conv1w.view(conv1w.size(0), 1, self.conv1.kernel_size[0], self.conv1.kernel_size[1])
        fusedconv.weight.data[:, 0, :, :] = conv1w
        # Prepare filters
        ft2 = self.conv2.weight[:, 0, :, :]
        w2 = self.bn2.weight.reshape(-1) * (self.conv2.stride[0] - 1) / 2.0
        g2 = self.bn2.weight.reshape(-1) * self.bn2.eps
        m2 = -self.bn2.running_mean.reshape(-1) * self.bn2.weight.reshape(-1) * (self.conv2.stride[0] - 1) / 2.0
        # Apply filters
        conv2w = torch.cat([
            ft2 * (w2 + 1) / (g2 + 1) + m2,
            ft2 * (w2 + 1) / (g2 + 1) - m2,
        ], 0)
        conv2w = conv2w.view(conv2w.size(0), conv2w.size(1), conv2w.size(2), conv2w.size(3))
        fusedconv.weight.data[:, 1:, :, :] = conv2w
        # Bias is a simple copy
        fusedconv.bias.data = self.conv2.bias.data.clone()
        return fusedconv

    def fuse(self):
        fused_conv = self.fuse_conv_bn()
        # BatchNorm scales input by 1/sqrt(variance + eps) and then
        # adds `-1*mean/sqrt(variance + eps)`. Variance and eps are
        # fused into the bias.
        fused_conv.bias.data = self.bn2.bias.data.clone() + \
                               self.bn2.weight.data.mul(self.bn2.running_mean).div(
                                   self.bn2.running_var.add(self.bn2.eps).sqrt()) * \
                               self.conv2.bias.data
        self.__class__ = nn.Conv2d
        self.__dict__ = fused_conv.__dict__
        self.weight = fused_conv.weight
        self.bias = fused_conv.bias

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 32, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 64, kernel_size=3, padding=1, stride=1, expansion=1)
        self.layer2 = Block(64, 128, kernel_size=3, padding=1, stride=1, expansion=1)
        self.avg_pool = nn.AdaptiveAvgPool2d( (1, 1) )
        self.classifier = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()