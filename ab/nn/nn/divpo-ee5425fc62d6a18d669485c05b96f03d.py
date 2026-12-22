import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise Conv + Pointwise Conv (3x3 DW Conv -> 1x1 Conv) """
    def __init__(self, in_channels, out_channels, stride=1, expansion_ratio=3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expansion_ratio),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion_ratio, in_channels * expansion_ratio, 3, stride, 1, groups=in_channels * expansion_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expansion_ratio),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion_ratio, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion_ratio=2),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, expansion_ratio=2),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 64, stride=2),
            Block(64, 64, expansion_ratio=2),
            Block(64, 64, expansion_ratio=2),
            Block(64, 64, expansion_ratio=2),
            Block(64, 64, expansion_ratio=2),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(64, 128, stride=2),
            Block(128, 128, expansion_ratio=2),
            Block(128, 128, expansion_ratio=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()