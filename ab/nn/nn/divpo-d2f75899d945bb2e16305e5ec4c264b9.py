import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_same_padding(kernel_size):
    if isinstance(kernel_size, tuple):
        assert len(kernel_size) == 2, 'Expected kernel size of length 2'
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
    else:
        padding = kernel_size // 2
    return padding

def get_same_padding_2d(kernel_size):
    if isinstance(kernel_size, tuple):
        assert len(kernel_size) == 2, 'Expected kernel size of length 2'
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
    else:
        padding = (kernel_size // 2, kernel_size // 2)
    return padding

class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1):
        super().__init__()
        padding = get_same_padding(kernel_size)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                              padding=padding, dilation=dilation, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dilation=1, groups=1):
        super().__init__()
        self.conv1 = ConvLayer(in_channels, out_channels, 3, stride=stride, dilation=dilation, groups=groups)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = ConvLayer(out_channels, out_channels, 3, stride=1, dilation=dilation, groups=groups)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                ConvLayer(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])                                    # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ResBlock(32, 32, stride=1, dilation=1, groups=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvLayer(32, 64, kernel_size=3, stride=1, dilation=1, groups=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)
        self.dropout = nn.Dropout(p=0.5)

        self.build(in_shape, out_shape, prm, device)

    def build(self, in_shape, out_shape, prm, device):
        self.to(device)
        self.criterion = nn.CrossEntropyLoss().to(device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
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
            self.optimizer.step()

    def forward(self, x):
        x = self.stem(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
            momentum=prm.get('momentum', 0.9)
        )