import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4, se_ratio=0.25):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, groups=hidden_channels),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            SqueezeExcite(hidden_channels, se_ratio=se_ratio),
            nn.Conv2d(hidden_channels, out_channels, 1)
        )

    def forward(self, x):
        return self.bottleneck(x)

class SqueezeExcite(nn.Module):
    def __init__(self, input_channels, se_ratio=0.25):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(input_channels, int(input_channels * se_ratio), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(input_channels * se_ratio), input_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.se(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        layers = [
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, se_ratio=0.25),
            Block(32, 32, se_ratio=0.25),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 2, 4, se_ratio=0.25),
            Block(64, 64, se_ratio=0.25),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 2, 4, se_ratio=0.25),
            Block(128, 128, se_ratio=0.25),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d(6),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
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