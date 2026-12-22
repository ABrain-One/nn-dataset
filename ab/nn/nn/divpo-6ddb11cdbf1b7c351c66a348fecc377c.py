import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Dropout(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Dropout(0.3),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            Block(128),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Dropout(0.4),
        )
        self.classifier = nn.Linear(128, num_classes)

        self._make_layers(in_shape)

    def _make_layers(self, in_shape):
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        layers = []
        layers.append(nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(32))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        layers.append(Block(32))
        layers.append(nn.Dropout(0.2))
        layers.append(nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(64))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        layers.append(Block(64))
        layers.append(nn.Dropout(0.3))
        layers.append(nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(128))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        layers.append(Block(128))
        layers.append(nn.Dropout(0.4))
        layers.append(nn.AdaptiveAvgPool2d((6, 6)))
        layers.append(nn.Conv2d(128, 64, kernel_size=1, stride=1, padding=0))
        self.features_extra = nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(features={self.features}, features_extra={self.features_extra}, classifier={self.classifier})'

    def __sizeof__(self):
        return sum(p.numel() for p in self.parameters())
    def __add__(self, other):
        return sum(p.numel() for p in self.parameters()) + sum(p.numel() for p in other.parameters())
    def __sub__(self, other):
        return sum(p.numel() for p in self.parameters()) - sum(p.numel() for p in other.parameters())
    def __mul__(self, other):
        return sum(p.numel() for p in self.parameters()) * sum(p.numel() for p in other.parameters())
    def __floordiv__(self, other):
        return sum(p.numel() for p in self.parameters()) // sum(p.numel() for p in other.parameters())