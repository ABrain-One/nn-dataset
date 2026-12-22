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
        fused_conv = nn.Conv2d(
            self.conv1.in_channels,
            self.conv2.out_channels,
            kernel_size=self.conv1.kernel_size,
            stride=self.conv1.stride,
            padding=self.conv1.padding,
            bias=True
        ).requires_grad_(False)

        # Copy weights over
        fused_conv.weight[:, :self.conv1.weight.shape[1]] = self.conv1.weight
        fused_conv.weight[:, self.conv1.weight.shape[1]:] = self.conv2.weight
        fused_conv.bias = self.conv2.bias

        # Extract mean and variance from BN for normalization
        mean = self.bn1.running_mean
        var_sqrt = torch.sqrt(self.bn1.running_var + self.bn1.eps)

        # Generate beta and gamma according to mean and var_sqrt
        beta = -mean / var_sqrt
        gamma = self.bn2.weight / var_sqrt

        fused_bn = ABN(fused_conv, gamma=gamma, beta=beta)
        return fused_bn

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

class ABn(nn.Module):
    def __init__(self, conv, eps=1e-5):
        super(ABn, self).__init__()
        self.conv = conv
        self.norm = nn.BatchNorm2d(conv.weight.shape[0], eps=eps)

    def forward(self, x):
        return self.norm(self.conv(x))

class ABN(nn.Module):
    def __init__(self, conv, eps=1e-5, momentum=0.02):
        super(ABN, self).__init__()
        self.abn = nn.Sequential(ABn(conv, eps), nn.ReLU(inplace=True))
        self.momentum = momentum

    def forward(self, x):
        return self.abn(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = Block(32, 32, expansion=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(32, 64, kernel_size=3, padding=1, stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block3 = Block(64, 64, kernel_size=3, padding=1, stride=1)
        self.avg_pool = nn.AdaptiveAvgPool2d(output_size=(6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.avg_pool(self.block3(x))
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()