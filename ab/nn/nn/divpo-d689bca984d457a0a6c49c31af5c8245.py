import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            nn.MaxPool2d(2, 2),
            Block(32),
            nn.MaxPool2d(2, 2),
            Block(32),
            nn.MaxPool2d(2, 2),
            Block(32),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.block = nn.Sequential(
            Block(32),
            nn.Dropout(p=0.5),
            Block(32),
            nn.Dropout(p=0.5),
            Block(32)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes)
        )

        self.to(device)
        self._make_criterion(prm)
        self._make_optimizer(prm, device)

    def _make_criterion(self, prm):
        self.criteria = nn.CrossEntropyLoss()

    def _make_optimizer(self, prm, device):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self._make_criterion(prm)
        self._make_optimizer(prm, self.device)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"stem={self.stem}, "
            f"block={self.block}, "
            f"classifier={self.classifier}"
            f")"
        )

    def __sizeof__(self):
        return sum(p.numel() for p in self.parameters())
## Arithmetic Progression ##