import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            # Pointwise convolution
            nn.Conv2d(in_channels, out_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels * expansion),
            nn.ReLU6(inplace=True),

            # Depthwise convolution
            nn.Conv2d(out_channels * expansion, out_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=out_channels * expansion, bias=False),
            nn.BatchNorm2d(out_channels * expansion),
            nn.ReLU6(inplace=True),

            # Projection convolution
            nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            # 3x3 reduction (2D kernel)
            Block(3, 16, stride=2, expansion=1),
            Block(16, 24, stride=2, expansion=6),
            Block(24, 40, stride=2, expansion=6),
            Block(40, 80, stride=2, expansion=6),

            # Inverted residual blocks, 4 sets
            Block(80, 80, stride=1, expansion=6),
            Block(80, 80, stride=1, expansion=6),
            Block(80, 80, stride=1, expansion=6),
            Block(80, 80, stride=1, expansion=6),

            # 3x3 expansion (2D kernel)
            Block(80, 96, stride=2, expansion=6),

            # 3x3 expansion (2D kernel)
            Block(96, 96, stride=1, expansion=6),
            nn.Conv2d(96, 160, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.classifier = nn.Linear(160, out_shape[0])

    def forward(self, x):
        x = self.features(x)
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