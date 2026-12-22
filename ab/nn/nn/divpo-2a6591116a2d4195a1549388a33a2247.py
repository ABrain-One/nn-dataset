import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    # Note: this block is a duplicate of the one you provided.
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3, stride, 1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 1),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            Block(64, 64, 1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.blocks = nn.Sequential(
            Block(64, 96, 1, expansion=6),
            Block(96, 96, 1),
            Block(96, 96, 1),
            Block(96, 192, 2, expansion=6),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 2, expansion=6),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 192, 1),
            Block(192, 320, 2, expansion=6),
            nn.AdaptiveAvgPool2d(1)
        )

        self.classifier = nn.Linear(320, num_classes)

        self.momentum_model = None
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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

    def register_momentum_model(self, model):
        self.momentum_model = model