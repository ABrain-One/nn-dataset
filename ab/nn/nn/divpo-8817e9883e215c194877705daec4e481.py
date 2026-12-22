import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expand_ratio=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )
        if expand_ratio != 1:
            self.conv1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * expand_ratio, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels * expand_ratio),
                nn.ReLU6(inplace=True)
            )
        else:
            self.conv1 = nn.Sequential()

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        self._set_channels(32)
        self.features = nn.Sequential(
            Block(32, 32, expand_ratio=1),
            Block(32, 32, expand_ratio=1),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 64, expand_ratio=1),
            Block(64, 64, expand_ratio=1),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, expand_ratio=1),
            Block(128, 128, expand_ratio=1),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(128, 256, kernel_size=3, stride=1, padding=1),
            Block(256, 256, expand_ratio=1),
            Block(256, 256, expand_ratio=1)
        )
        self._set_channels(256)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, out_shape[0])
        )

    def _set_channels(self, channels):
        self.in_channels = channels

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __next_multiple(self, n, base=32):
        return int(base * ((n - 1) // base + 1))