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
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, 2)
        )
        self.layer1 = nn.Sequential(
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1),
        )
        self.layer2 = nn.Sequential(
            nn.AvgPool2d(2, 2),
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
        )
        self.layer3 = nn.Sequential(
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
        )
        self.layer4 = nn.Sequential(
            Block(128, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

        momentum = prm.get('momentum', 0.9)
        for m in self.stem:
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = momentum
        for m in self.layer1:
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = momentum
        for m in self.layer2:
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = momentum
        for m in self.layer3:
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = momentum
        for m in self.layer4:
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = momentum

    def learnable_params(self):
        return [param for param in self.stem.parameters()] +\
            [param for param in self.layer1.parameters()] +\
            [param for param in self.layer2.parameters()] +\
            [param for param in self.layer3.parameters()] +\
            [param for param in self.layer4.parameters()] +\
            [param for param in self.classifier.parameters()]

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.learnable_params(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()