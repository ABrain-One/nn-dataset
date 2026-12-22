import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        dropout = prm.get('dropout', 0.0)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion=4),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 64, expansion=4),
            Block(64, 64, expansion=4),
            Block(64, 128, expansion=4),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(128, 256, expansion=4)
        )

        self.blocks = nn.Sequential(
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Dropout(p=dropout),
            nn.Flatten(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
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

class Projector(nn.Module):
    def __init__(self, in_shape: torch.Size, out_channels: int, prm: dict):
        super().__init__()
        self.device = torch.device('cpu')
        self.prm = {'lr': 0.001, 'momentum': 0.99, 'weight_decay': 0.0}[prm['objective']]
        in_channels = in_shape[1] if in_shape.dim() > 3 else in_shape[0]
        self.model = Net(in_shape, out_shape=(out_channels,), prm={'lr': self.prm, 'momentum': self.prm, 'weight_decay': 0.0}, device=self.device)

    def train_setup(self, prm):
        self.model.train_setup({'lr': self.prm, 'momentum': self.prm, 'weight_decay': 0.0})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}