import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, out_shape[0])

        self.to(device)
        self.criteria = (
            nn.CrossEntropyLoss().to(device),
        )
        self.optimizer = self.configure_optimizers(prm)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.max_pool2d(x, 2, 2)
        x = self.conv1(x)
        x = nn.functional.max_pool2d(x, 2, 2)
        x = self.conv2(x)
        x = self.conv3(x)
        x = nn.functional.max_pool2d(x, 2, 2)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (
            nn.CrossEntropyLoss().to(self.device),
        )
        self.optimizer = self.configure_optimizers(prm)

    def learn(self, train_data):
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

    def configure_optimizers(self, prm):
        lr = prm.get('lr', 1e-3)
        momentum = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=lr,
            momentum=momentum
        )
        return self.optimizer

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return ['lr', 'momentum']

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = Block(in_shape[1], 32)
        self.block1 = Block(32, 32)
        self.block2 = Block(32, 64)
        self.block3 = Block(64, 64)
        self.block4 = Block(64, 128)
        self.block5 = Block(128, 128)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, out_shape[0])

        self.to(device)
        self.criteria = (
            nn.CrossEntropyLoss().to(device),
        )
        self.optimizer = self.configure_optimizers(prm)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.max_pool2d(x, 2, 2)
        x = self.block1(x)
        x = self.block2(x)
        x = nn.functional.max_pool2d(x, 2, 2)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (
            nn.CrossEntropyLoss().to(self.device),
        )
        self.optimizer = self.configure_optimizers(prm)

    def learn(self, train_data):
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

    def configure_optimizers(self, prm):
        lr = prm.get('lr', 1e-3)
        momentum = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=lr,
            momentum=momentum
        )
        return self.optimizer

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']

def supported_hyperparameters():
    return ['lr', 'momentum']