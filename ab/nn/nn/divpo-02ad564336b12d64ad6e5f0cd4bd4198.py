import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        self.use_resdiual = self.stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * self.expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * self.expand_ratio),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * self.expand_ratio, in_channels * self.expand_ratio, 3, stride, 1, groups=in_channels * self.expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * self.expand_ratio),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * self.expand_ratio, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_resdiual:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),

            Block(32, 32, expansion=1),
            Block(32, 32, expansion=1),

            Block(32, 64, stride=2, expansion=4),
            Block(64, 64, expansion=1),
            Block(64, 64, expansion=1),

            Block(64, 128, stride=2, expansion=4),
            Block(128, 128, expansion=1),
            Block(128, 128, expansion=1),
            Block(128, 128, expansion=1),

            Block(128, 256, stride=2, expansion=4),
            Block(256, 256, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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

    # Edge-friendly latency target: ensure all layer shapes are constants and no large tensor ops
    # Keep filter count low to fit into memory (e.g., <=64 for MobileNet-like)
    # Choose expansion ratios and block depths that mininize complexity while meeting params constraint