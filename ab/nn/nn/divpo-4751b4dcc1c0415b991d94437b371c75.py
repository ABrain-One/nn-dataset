import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, depthwise=False, drop_rate=0.):
        super().__init__()
        blocks = [
            (
                nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
                if depthwise else
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True)
                )
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1)
        ]
        if drop_rate > 0.:
            blocks.insert(3, nn.Dropout2d(drop_rate))
        self.block = nn.Sequential(*blocks)

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, drop_rate=0.1),
            nn.MaxPool2d(2, 2)
        )

        self.blocks = nn.Sequential(
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, depthwise=True),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, depthwise=True),
            Block(128, 128, drop_rate=0.1),
            nn.MaxPool2d(2, 2)
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, out_shape[0])
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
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