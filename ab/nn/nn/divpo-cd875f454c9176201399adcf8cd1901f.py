import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, stride=1)
        self.stem_bn = nn.BatchNorm2d(64)
        self.activation = nn.ReLU()
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.grid = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=1)
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, stride=1)
        )
        self.pool1 = nn.MaxPool2d(3, stride=2, padding=1)
        self.grid1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, groups=128),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=1)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, stride=1)
        )
        self.pool2 = nn.MaxPool2d(3, stride=2, padding=1)
        self.grid2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, groups=256),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=1)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, stride=1)
        )
        self.pool3 = nn.MaxPool2d(3, stride=2, padding=1)
        self.grid3 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1, groups=512),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=1)
        )
        self.pool4 = nn.MaxPool2d(3, stride=2, padding=1)
        self.classifier = nn.Linear(512, num_classes)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.activation(x)
        x = self.pool(x)
        y = x
        x = self.grid(x)
        x = x + y
        x = self.block1(x)
        x = self.pool1(x)
        y = x
        x = self.grid1(x)
        x = x + y
        x = self.block2(x)
        x = self.pool2(x)
        y = x
        x = self.grid2(x)
        x = x + y
        x = self.block3(x)
        x = self.pool3(x)
        y = x
        x = self.grid3(x)
        x = x + y
        x = self.pool4(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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