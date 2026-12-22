import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, groups=1, expand_ratio=1, drop_prob=0.):
        super().__init__()
        hidden_channel = in_channels * expand_ratio
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_channel, hidden_channel, kernel_size, stride, padding, groups=hidden_channel, bias=False),
            nn.BatchNorm2d(hidden_channel),
            # pw-linear
            nn.Conv2d(hidden_channel, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x):
        x = self.conv(x)
        x = self.dropout(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 3, 1, 1, 1),
            Block(32, 32, 3, 1, 1, 1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 64, 3, 1, 1, 1),
            Block(64, 64, 3, 1, 1, 1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(64, 128, 3, 1, 1, 1),
            Block(128, 128, 3, 1, 1, 1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(128, 256, 3, 1, 1, 1),
            Block(256, 256, 3, 1, 1, 1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(256, 512, 3, 1, 1, 1),
            Block(512, 512, 3, 1, 1, 1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.classifier = nn.Linear(512, num_classes)

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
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