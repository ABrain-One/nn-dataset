import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.stride = stride
        self.expansion = expansion

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels * self.expansion, out_channels * self.expansion, kernel_size=3, stride=stride, padding=1, groups=out_channels * self.expansion, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels * self.expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.block(x)
        out += self.shortcut(x)
        return nn.ReLU6(inplace=True)(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.in_channels = 32
        self.dropout_rate = prm.get('dropout', 0.3)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, self.in_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU6(inplace=True),
            Block(self.in_channels, self.in_channels, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(self.in_channels, self.in_channels * 3, stride=1, expansion=3),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(self.in_channels * 3, self.in_channels * 3, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(self.in_channels * 3, self.in_channels * 6, stride=1, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_rate),
            nn.Conv2d(self.in_channels * 6, self.in_channels * 6, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.in_channels * 6),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.in_channels * 6, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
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