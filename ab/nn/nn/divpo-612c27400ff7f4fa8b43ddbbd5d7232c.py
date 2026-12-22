import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.criteria = None
        self.optimizer = None
        self.conv1 = None
        self.pool = None
        self.bn1 = None
        self.relu = None
        self.maxpool = None
        self.layer1 = None
        self.layer2 = None
        self.layer3 = None
        self.avgpool = None
        self.fc = None
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)
        self.layer1 = nn.Sequential()
        self.layer1.add_module('0', nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False))
        self.layer1.add_module('1', nn.BatchNorm2d(64))
        self.layer1.add_module('2', nn.ReLU(inplace=True))
        self.layer1.add_module('3', nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False))
        self.layer1.add_module('4', nn.BatchNorm2d(64))
        self.layer1.add_module('5', nn.ReLU(inplace=True))
        self.layer2 = nn.Sequential()
        self.layer2.add_module('0', nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False))
        self.layer2.add_module('1', nn.BatchNorm2d(128))
        self.layer2.add_module('2', nn.ReLU(inplace=True))
        self.layer2.add_module('3', nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False))
        self.layer2.add_module('4', nn.BatchNorm2d(128))
        self.layer3 = nn.Sequential()
        self.layer3.add_module('1', nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False))
        self.layer3.add_module('3', nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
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