import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.act1(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Dropout(0.2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(64 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, int(out_shape[0])),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm: dict):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', self.learning_rate),
            momentum=prm.get('momentum', self.momentum),
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(in_channels={self.in_channels}, learning_rate={self.learning_rate}, momentum={self.momentum})'

    def __sizeof__(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __add__(self, other):
        if not isinstance(other, Net):
            raise TypeError("Can only add Net instances")
        new_in_channels = min(self.in_channels, other.in_channels)
        new_lr = (self.learning_rate + other.learning_rate) / 2
        new_momentum = (self.momentum + other.momentum) / 2
        return Net(in_shape=(new_in_channels, 32, 32),
                   out_shape=(10,),
                   prm={'lr': new_lr, 'momentum': new_momentum},
                   device=self.device)

    def __sub__(self, other):
        if not isinstance(other, Net):
            raise TypeError("Can only subtract Net instances")
        new_in_channels = max(0, self.in_channels - other.in_channels)
        new_lr = abs(self.learning_rate - other.learning_rate)
        new_momentum = abs(self.momentum - other.momentum)
        return Net(in_shape=(new_in_channels, 32, 32),
                   out_shape=(10,),
                   prm={'lr': new_lr, 'momentum': new_momentum},
                   device=self.device)

    def __mul__(self, other):
        if not isinstance(other, Net):
            raise TypeError("Can only multiply Net instances")
        new_in_channels = int(self.in_channels * other.in_channels)
        new_lr = self.learning_rate * other.learning_rate
        new_momentum = self.momentum * other.momentum
        return Net(in_shape=(new_in_channels, 32, 32),
                   out_shape=(10,),
                   prm={'lr': new_lr, 'momentum': new_momentum},
                   device=self.device)

    def __truediv__(self, other):
        if not isinstance(other, Net):
            raise TypeError("Can only divide Net instances")
        new_in_channels = int(self.in_channels / other.in_channels)
        new_lr = self.learning_rate / other.learning_rate
        new_momentum = self.momentum / other.momentum
        return Net(in_shape=(new_in_channels, 32, 32),
                   out_shape=(10,),
                   prm={'lr': new_lr, 'momentum': new_momentum},
                   device=self.device)