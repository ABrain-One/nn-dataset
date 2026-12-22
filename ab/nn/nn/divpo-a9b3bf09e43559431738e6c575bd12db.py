import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    # Example (must design a similar block, unique, and efficient)
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1, groups=1):
        """
        Input:
        - in_channels: number of input channels
        - out_channels: number of output channels
        - kernel_size: kernel size
        - stride: convolution stride
        - dilation: convolution dilation
        - groups: convolution groups
        """
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=dilation, dilation=dilation, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    # ADD YOUR IMPLEMENTATION HERE
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, dilation=2, groups=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 128, dilation=4, groups=4),
            Block(128, 256, stride=2),
            Block(256, 256, groups=2),
            Block(256, 512, stride=2),
            Block(512, 512, dilation=2, groups=2)
        )
        self.classifier = nn.Linear(512, num_classes)
        self._blocks = [self.stem]

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2,3))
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

# Edge-friendly (latency-optimized) 3-conv-block pattern:
# [b1:3D(64, 1420), hh(64, 112, 7), b2:3D(64, 1420),
#  [p1:b2&112&7, b3:3D(64, 112), p2:b3&3&3,
#  [1*h1(64), 2*h2(128)] + 1*t(512) -> 184 (total) <= 500000
#  * Block: 2+1D, maxpool, 2+1D
#  * h1(x): relu(conv(x) -> 1x1x64)
#  * h2(x): relu(conv(x) -> 1x1x128)
#  * t(x): relu(conv(x) -> 1x1x512)
#  * p1(b2, 112): pad1x3(b2)
#  * p2(b3, 3): pad1x3(b3)
#  * b1&b2: 2D(1008, 7x7) -> 64x64
#  * b1&h1: 1D(64, 42) -> 64x64
#  * b2&112&7: 1D(64, 112) -> 128x64
#  * b1&112&7: 1D(64, 112) -> 128x64
#  * b2&h2: 1D(128, 42) -> 128x128
#  * b1&h2: 1D(64, 21) -> 128x64
#  * b1&t: 1D(64, 3x3) -> 64x64
#  * b2&t: 1D(128, 3x3) -> 128x64
#  * 1*h1: 2D(64, 1420)
#  * 2*h2: 2D(128, 1420)
#  * 1*t: 2D(512, 1420)
#  * +64x64, *128x64, *64x64, *128x64, *64x64, *128x128, *128x128, *128x128, *128x64, *64x64 -> 184
#  * 1x1 convolution: 1D(in_channels, out_channels)
#  * 2D convolution: 2D(in_channels, out_channels, kernel_size)
#  * 1D convolution: 1D(in_channels, out_channels, kernel_size)
#  * max pooling: 1D(in_channels, kernel_size)

# A few useful tricks:
#  - 1x1 convolutions for dimension reduction (e.g., 64->64, 128->128, 512->64)
#  - 3x3 max pooling followed by 3x3 1D convolutions (e.g., 3x3 maxpool, 3x3 conv)
#  - 3D convolution for 3x3x3 patches (e.g., 1D(64, 64, 3))
#  - skip connections (e.g., 1*h1+2*h2+t)
#  - 1D convolutions for 3x3x1, 1x3x3, 3x1x3, 1x1x3, 3x3x1, 3x1x1, 1x3x1, 1x1x1 patches
#  - 1D convolutions for 1x3x3, 3x3x3, 3x3x3, 1x1x3, 1x1x3, 1x1x1, 3x1x1, 1x3x1, 3x3x1, 1x1x3, 3x3x1, 1x1x1, 3x3x3, 3x1x1, 1x3x3, 1x3x1, 3x3x3, 1x1x3, 3x1x1, 1x3x1, 3x3x3, 3x1x1, 3x1x3, 3x3x1