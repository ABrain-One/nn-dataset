import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            Block(in_shape[1], 32, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2)
        )
        self.layer1 = nn.Sequential(Block(32, 32, padding=1))
        self.layer2 = nn.Sequential(
            Block(32, 32, padding=1),
            nn.MaxPool2d(2, 2)
        )
        self.layer3 = nn.Sequential(
            Block(32, 64, stride=2),
            Block(64, 64, padding=1)
        )
        self.layer4 = nn.Sequential(
            Block(64, 64, padding=1),
            Block(64, 64, padding=1),
            nn.MaxPool2d(2, 2)
        )
        self.layer5 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128, padding=1),
            Block(128, 128, padding=1)
        )
        self.layer6 = Block(128, 128, padding=1)
        self.layer7 = nn.Sequential(
            Block(128, 128, padding=1),
            Block(128, 128, padding=1),
            Block(128, 128, padding=1),
            Block(128, 128, padding=1)
        )
        self.layer8 = nn.Sequential(
            Block(128, 128, padding=1),
            Block(128, 128, padding=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.layer9 = nn.Sequential(
            Block(128, 128, padding=1),
            Block(128, 128, padding=1),
            Block(128, 128, padding=1),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        self.layer10 = nn.Sequential(
            Block(128, 128, padding=1),
            Block(128, 128, padding=1),
            Block(128, 128, padding=1),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.layer11 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64, out_shape[0])
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 1e-4)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.layer8(x)
        x = self.layer9(x)
        x = self.layer10(x)
        x = self.layer11(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 1e-4)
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