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
        self.conv2 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_channels)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.se(x)
        x = self.bn2(self.conv2(x))
        return x

    def fuse(self):
        if isinstance(self.bn1, nn.BatchNorm2d) and isinstance(self.conv2, nn.Conv2d) and isinstance(self.bn2, nn.BatchNorm2d):
            w1, b1 = self.conv1.weight, self.conv1.bias if self.conv1.bias is not None else None
            w2, b2 = self.conv2.weight, self.conv2.bias if self.conv2.bias is not None else None
            b1 = b1.reshape(b1.shape[0], 1) if b1 is not None else None
            b2 = b2.reshape(b2.shape[0], 1) if b2 is not None else None
            w = w2 * (self.bn2.weight.reshape(w2.shape[1], 1, 1, 1) * torch.sqrt(self.bn2.running_var.reshape(w2.shape[1], 1, 1, 1) + 1e-5)).reshape(w2.shape[1], -1)
            b = (b2 + self.bn2.weight.reshape(w2.shape[1], 1) * self.bn2.bias.reshape(w2.shape[1], 1) * torch.sqrt(self.bn2.running_var.reshape(w2.shape[1], 1) + 1e-5) - self.bn2.running_mean.reshape(w2.shape[1], 1)) if b1 is not None and b2 is not None else None
            self.conv1.weight.data.copy_(w1 * w)
            if b is not None:
                self.conv1.bias.data.copy_(b1 * b + b2)
            self.conv1.out_channels = w.shape[1]
            self.__delattr__('bn1')
            self.__delattr__('bn2')
            self.__delattr__('se')
            self.requires_grad_(False)

class SEBlock(nn.Module):
    def __init__(self, channel):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // 16, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // 16, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x).reshape(b, c)
        y = self.fc(y).reshape(b, c, 1, 1)
        return x * y.reshape(b, c, 1, 1)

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
            Block(32, 64, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fuse_mode = prm.get('fuse_mode', 'all') if prm.get('fuse_mode') else None
        if self.fuse_mode and self.fuse_mode.lower() == 'all':
            self.fuse_all_modules()
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def fuse_all_modules(self) -> None:
        """Fuse all Conv2d-BatchNorm2d for accelerating inference.
        """
        def _inner(m: nn.Module):
            if not isinstance(m, nn.BatchNorm2d):
                for child_m in m.children():
                    _inner(child_m)
            else:
                next(m.children()).fuse_()

        _inner(self.stem)
        _inner(self.layer1)
        _inner(self.layer2)
        _inner(self.layer3)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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