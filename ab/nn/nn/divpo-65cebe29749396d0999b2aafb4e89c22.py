import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expansion = expansion
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * self.expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * self.expansion),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * self.expansion, in_channels * self.expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * self.expansion, bias=False),
            nn.BatchNorm2d(in_channels * self.expansion),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * self.expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bottleneck(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = nn.Sequential(
            Block(in_channels=in_shape[1], out_channels=32, stride=2, expansion=1),
            Block(in_channels=32, out_channels=32, stride=1, expansion=1),
            Block(in_channels=32, out_channels=64, stride=2, expansion=4),
            Block(in_channels=64, out_channels=64, stride=1, expansion=4),
            Block(in_channels=64, out_channels=128, stride=2, expansion=4),
            Block(in_channels=128, out_channels=128, stride=1, expansion=4),
            Block(in_channels=128, out_channels=256, stride=2, expansion=4),
            Block(in_channels=256, out_channels=256, stride=1, expansion=4)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, out_shape[0])
        self.in_channels = in_shape[1]
        self.hyperparameters = {
            'lr': prm.get('lr', 0.01),
            'momentum': prm.get('momentum', 0.9),
            'dropout': prm.get('dropout', 0.0)
        }

    def forward(self, x):
        x = self.blocks(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self.criterion = nn.CrossEntropyLoss()
        self.dropout = nn.Dropout(prm.get('dropout', 0.0))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()