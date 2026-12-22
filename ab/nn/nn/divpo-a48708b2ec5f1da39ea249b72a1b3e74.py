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
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),
            Block(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            Block(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            Block(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            Block(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        )
        self.layer1 = nn.Sequential(
            Block(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            Block(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        )
        self.layer2 = nn.Sequential(
            Block(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1),
            Block(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        )
        self.layer3 = nn.Sequential(
            Block(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),
            Block(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        )
        self.layer4 = nn.Sequential(
            Block(in_channels=256, out_channels=512, kernel_size=3, stride=2, padding=1),
            Block(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, out_shape[0])

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()