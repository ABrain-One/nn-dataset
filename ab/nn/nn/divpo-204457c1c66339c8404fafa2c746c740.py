import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        hidden_channel = int(out_channels * expansion)
        self.bottleneck = nn.Sequential(
            # Layer1
            nn.Conv2d(in_channels, hidden_channel, 1),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),
            # Layer2
            nn.Conv2d(hidden_channel, hidden_channel, 3, stride, 1, groups=hidden_channel),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),
            # Layer3
            nn.Conv2d(hidden_channel, out_channels, 1),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        out = self.bottleneck(x)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 2),
            Block(32, 64, 2),
            Block(64, 128, 2),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.blocks = nn.Sequential(
            Block(128, 128),
            Block(128, 128),
            Block(128, 256, 2),
            Block(256, 256),
            Block(256, 256),
            Block(256, 256),
            Block(256, 256, 2),
            Block(256, 256),
            Block(256, 512, 2),
            Block(512, 512)
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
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