import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.expansion = expansion

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * self.expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * self.expansion),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * self.expansion, in_channels * self.expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * self.expansion, bias=False),
            nn.BatchNorm2d(in_channels * self.expansion),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * self.expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.bottleneck(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        dropout = prm.get('dropout', 0.0)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, 1),
            Block(32, 32, 2),
            Block(32, 64, 1),
            Block(64, 64, 2),
            Block(64, 96, 1),
            Block(96, 96, 1),
            Block(96, 96, 1)
        )

        self.blocks = nn.Sequential(
            Block(96, 96, 1),
            Block(96, 96, 1),
            Block(96, 96, 1),
            Block(96, 96, 1),
            Block(96, 192, 2),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1)
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(192, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x

    def train_setup(self, prm):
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