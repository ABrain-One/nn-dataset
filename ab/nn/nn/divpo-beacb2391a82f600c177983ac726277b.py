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
                self.conv1.out_channels,
                kernel_size=self.conv1.kernel_size,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                bias=True
            ).requires_grad_(False).to(self.conv1.weight.device)
        )
        # prepare filter
        w_conv = self.conv1.weight.clone().view(self.conv1.out_channels, -1)
        w_bn = self.bn1.weight.clone()
        b_bn = self.bn1.bias.clone()
        if self.bn1.momentum is None:
            mean = 0
            var = 1
        else:
            mean = self.bn1.running_mean
            var = self.bn1.running_var / (1 - self.bn1.momentum)
        std = torch.sqrt(var + 1e-5)
        w_conv.mul_(w_bn.reshape(-1, 1))
        w_conv.mul_(std.reshape(1, -1))
        w_conv.add_(b_bn.reshape(1, -1))
        w_conv = w_conv.view_as(self.conv1.weight).clone()
        # prepare spatial transform matrix
        zeros = torch.zeros(w_conv.shape[0], 2, dtype=w_conv.dtype, device=w_conv.device)
        if self.conv1.padding > 0:
            id_ = torch.eye(2, dtype=w_conv.dtype, device=w_conv.device)
            set_ = torch.nn.Parameter(id_.unsqueeze(0).repeat(w_conv.shape[0], 1, 1), requires_grad=False)
            set_[:, 0, 0] = torch.sqrt(w_conv.shape[1] * std**2 + 1e-5)
            set_[:, 1, 1] = std
            set_[:, 0, 1] = id_[:, 1, 0] * (self.conv1.padding)
            w_conv = w_conv * set_.unsqueeze(2).unsqueeze(3)
        fusedconv.weight.data.copy_(w_conv)
        fusedconv.bias.data.copy_(self.conv2.weight.reshape(-1).clone())
        return fusedconv

    def fuse(self):
        # Fuse conv and bn for check-pointing
        fusedconv = self.fuse_conv_bn()
        # Free unused memory (should help with memory issues)
        del self.conv1
        del self.bn1
        del self.conv2
        del self.bn2
        self.__dict__.update(self.se.__dict__)
        self.conv1 = fusedconv
        return self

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
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1, expansion=1)
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.layer4 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 400)
        )
        self.classifier = nn.Linear(400, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.layer4(x)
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