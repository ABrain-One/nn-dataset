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
            # d=1, s=1 (no stride), n=3 (3 layers)
            # e.g. InvertedResidual(32, 32, 3, 1, 1, 1, 1, False)
            # Total params <= 500000
            # No pretrained weights

            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 3, 1, 1, 1, 1, False),
            InvertedResidual(32, 64, 3, 2, 1, 1, 1, False),
            InvertedResidual(64, 64, 3, 1, 1, 1, 1, False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 128, 3, 2, 1, 1, 1, False),
            InvertedResidual(128, 128, 3, 1, 1, 1, 1, False),
            InvertedResidual(128, 256, 3, 2, 1, 1, 1, False),
            InvertedResidual(256, 256, 3, 1, 1, 1, 1, False),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )
        self.to(device)
        self._criteria = (
            nn.CrossEntropyLoss().to(device),
        )
        self._optimizer = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.eval()
        self._optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self._criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self._optimizer.zero_grad()
            outputs = self(inputs)
            loss = self._criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self._optimizer.step()

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, use_se):
        super(InvertedResidual, self).__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        conv = InvertedConv(in_channels, out_channels, kernel_size, stride, padding, dilation, groups)
        bn = nn.BatchNorm2d(out_channels)
        act = nn.ReLU(inplace=True)
        self.blocks = nn.Sequential(conv, bn, act)
        if use_se:
            se = SEModule(out_channels, 4)
            self.blocks.add_module("se", se)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.blocks(x)
        else:
            return self.blocks(x)

class InvertedConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super(InvertedConv, self).__init__()
        if groups == 1:
            self.conv = depthwise_conv(in_channels, out_channels, kernel_size, stride, padding, dilation)
        else:
            self.conv = pointwise_conv(in_channels, out_channels, kernel_size, stride, padding, dilation)

    def forward(self, x):
        return self.conv(x)

def depthwise_conv(in_channels, out_channels, kernel_size, stride, padding, dilation):
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups=in_channels)

def pointwise_conv(in_channels, out_channels, kernel_size, stride, padding, dilation):
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups=1)

class SEModule(nn.Module):
    def __init__(self, channels, reduction):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y