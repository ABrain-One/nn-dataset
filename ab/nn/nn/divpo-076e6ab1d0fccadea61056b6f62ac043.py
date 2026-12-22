import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     InvertedResidual(32, 32, 1, 3, 16),
            #     InvertedResidual(32, 64, 2, 3, 16),
            #     InvertedResidual(64, 64, 1, 3, 16)
            # )
            # ... repeat structure above for each block ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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

# InvertedResidual (define inside Net class)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, out_channels_red):
        super().__init__()
        self.stride = stride
        self.out_channels_red = out_channels_red
        self.conv = nn.Sequential(
            # Pointwise convolution for expansion
            nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Depthwise convolution
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Pointwise convolution for projection
            nn.Conv2d(in_channels * expand_ratio, out_channels_red, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels_red)
        )
        # Skip connection
        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels_red:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels_red, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels_red)
            )

    def forward(self, x):
        out = self.conv(x)
        out = out + self.shortcut(x) if self.stride == 1 and in_channels != out_channels_red else out
        return out

# Estimated total params: 500000