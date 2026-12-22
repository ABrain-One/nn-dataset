import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.relu(self.bottleneck(x) + self.conv(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        layers = []
        blocks = [
            [32, 32, 3, 1],
            [32, 32, 3, 1],
            [32, 64, 3, 2],
            [64, 64, 3, 1],
            [64, 128, 3, 2],
            [128, 128, 3, 1]
        ]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32),
            Block(32, 32)
        )

        for i, (inp, outp, num_blocks, stride) in enumerate(blocks):
            layers.append(Block(inp, outp, stride=stride, expansion=2))
            for _ in range(num_blocks - 1):
                layers.append(Block(outp, outp, expansion=2))

        self.blocks = nn.Sequential(*layers)
        self.conv = nn.Conv2d(128, num_classes, 1, bias=False)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.conv(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return self.__class__.__name__

def supported_hyperparameters():
    return {'lr', 'momentum'}