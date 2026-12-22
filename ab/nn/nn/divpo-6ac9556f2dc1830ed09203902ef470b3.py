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
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. block(in_channels, mid_channels, 3, 1, 1),
            # ... repeat 3-5 times ...
            # No final linear layer; use the following class instead:
            Classifier(32, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.max_pool2d(x, 2, 2)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, kernel_size, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.conv = nn.Sequential(
            # Expansion phase
            nn.Conv2d(in_channels, mid_channels * expand_ratio, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU(inplace=True),
            # Depthwise convolution
            nn.Conv2d(mid_channels * expand_ratio, mid_channels * expand_ratio, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=mid_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU(inplace=True),
            # Projection phase
            nn.Conv2d(mid_channels * expand_ratio, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.stride == 1:
            return x + self.conv(x)
        else:
            return self.conv(x) + self.shortcut(x)

class Classifier(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        # Final block for InvertedResiduals (e.g., 3x3 conv, avg pool, and linear)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(in_channels * 6 * 6, num_classes)
        )

    def forward(self, x):
        return self.block(x)