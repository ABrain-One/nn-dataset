import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(32, 32, 1, 1, 0.1, True),
            Block(32, 32, 3, 1, 0.1, False)
        )
        self.layer2 = nn.Sequential(
            Block(32, 64, 1, 1, 0.1, True),
            Block(64, 64, 3, 2, 0.1, False),
            Block(64, 64, 1, 1, 0.1, True),
            Block(64, 64, 3, 1, 0.1, False)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, 1, 1, 0.2, True),
            Block(128, 128, 3, 2, 0.2, False),
            Block(128, 128, 1, 1, 0.2, True),
            Block(128, 128, 3, 1, 0.2, False)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, 1, 1, 0.3, True),
            Block(256, 256, 3, 2, 0.3, False),
            Block(256, 256, 1, 1, 0.3, True),
            Block(256, 256, 3, 1, 0.3, False)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(4096, num_classes)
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
            weight_decay=prm.get('weight_decay', 0.0001)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dropout, apply_relu):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(p=dropout) if apply_relu else None
        self.relu = nn.ReLU(inplace=True) if apply_relu else None

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        if self.dropout is not None:
            x = self.dropout(x)
        if self.relu is not None:
            x = self.relu(x)
        return x