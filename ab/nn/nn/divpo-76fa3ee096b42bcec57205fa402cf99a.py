import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input shape
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128),
            nn.MaxPool2d(2, 2),
            Block(128, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 256)
        )
        self.classifier = nn.Linear(256, num_classes)
        self.apply_dropout = False

        if prm.get('dropout'):
            dropout = prm.get('dropout', 0.0)
            self.dropout = nn.Dropout(dropout)
            self.apply_dropout = True
        self.to(self.device)
        self._blocks = []
        for k, v in self.named_children():
            if k == "stem":
                self._blocks.extend(v)
            if k == "dropout":
                self._blocks.append(v)
        self._blocks = nn.Sequential(*self._blocks)
        self._head = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self._blocks(x)
        B = x.shape[0]
        x = x.mean(dim=[2, 3])
        x = self._head(x)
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

class EfficientBlock(nn.Module):
    def __init__(self, in_channels, out_channels, depthwise=False, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            Block(in_channels, out_channels, groups=groups),
            Block(out_channels, out_channels, groups=groups)
        )

    def forward(self, x):
        return self.block(x)

class EfficientBlockV2(nn.Module):
    def __init__(self, in_channels, out_channels, depthwise=False, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            Block(in_channels, out_channels, groups=groups),
            Block(out_channels, out_channels, groups=groups)
        )

    def forward(self, x):
        return self.block(x)

class EfficientChannelAttn(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels)
        )

    def forward(self, x):
        return x * self.conv(self.pool(x))

class EfficientStage(nn.Module):
    def __init__(self, in_channels, out_channels, depthwise=False, n_blocks=1):
        super().__init__()
        self.blocks = nn.ModuleList([
            EfficientBlock(in_channels, out_channels, depthwise)
            for _ in range(n_blocks)
        ])
        self.depthwise_conv = None
        if depthwise:
            self.depthwise_conv = nn.Sequential(
                EfficientChannelAttn(out_channels),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels)
            )
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        if self.depthwise_conv:
            x = self.depthwise_conv(x)
        return self.pool(x)

class EfficientNet(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_shape[1], 16),
            EfficientStage(16, 24, depthwise=True, n_blocks=2),
            EfficientStage(24, 40, n_blocks=3),
            EfficientStage(40, 80, depthwise=True, n_blocks=3)
        )
        self.head = nn.Linear(80, num_classes)
        self.to(self.device)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=[2, 3])
        x = self.head(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}