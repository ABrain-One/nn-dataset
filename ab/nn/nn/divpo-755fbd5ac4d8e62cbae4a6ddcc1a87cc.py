import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, act='relu'):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True) if act == 'relu' else nn.Hardswish(),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return x + self.conv(x) if self.use_res else self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            # (B, 3, 32, 32) -> (B, 32, 8, 8)
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            # (B, 32, 8, 8) -> (B, 32, 4, 4)
            Block(32, 32, stride=2),
            # (B, 32, 4, 4) -> (B, 64, 4, 4)
            Block(32, 64, expand_ratio=6),
            # (B, 64, 4, 4) -> (B, 72, 4, 4)
            Block(64, 72, expand_ratio=6, act='swish'),
            # (B, 72, 4, 4) -> (B, 72, 2, 2)
            Block(72, 72, stride=2),
            # (B, 72, 2, 2) -> (B, 120, 2, 2)
            Block(72, 120, expand_ratio=6),
            # (B, 120, 2, 2) -> (B, 120, 1, 1)
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        self.classifier = nn.Linear(120, num_classes)

    def forward(self, x):
        # Forward pass
        x = self.stem(x)
        x = self.classifier(x)
        return x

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

class Block(nn.Module):
    """ Expand channels then apply pointwise """
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, act='relu'):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True) if act == 'relu' else nn.Hardswish(),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return x + self.conv(x) if self.use_res else self.conv(x)

# Ensure this is the ONLY output of the program
prm = {'lr': 0.01, 'momentum': 0.9}
class Param:
    def __init__(self, d): self.d = d
    def __getattr__(self, x): return self.d[x]
    def __getitem__(self, x): return self.d[x]
class args: model_name = 'model_temp_name'
inp_shape = [(4, 16, 28, 28), 'B,C,H,W']
device = torch.device('cpu')

target_flops = 500000
best_rate = 0
best_model = None

import torch.nn.functional as F
from torch.nn import Module, Softmax


def get_kernel_size(self):
    """
    Get the kernel size of the 1st conv layer in the model.
    """
    for module in self.children():
        if isinstance(module, nn.Conv2d):
            return module.kernel_size
    raise ValueError("No Conv2d layer found")

def get_padding(self):
    """
    Get the padding of the 1st conv layer in the model.
    """
    for module in self.children():
        if isinstance(module, nn.Conv2d):
            return module.padding
    raise ValueError("No Conv2d layer found")

def get_out_channels(self):
    """
    Get the output channels of the 1st conv layer in the model.
    """
    for module in self.children():
        if isinstance(module, nn.Conv2d):
            return module._get_npu_shape()[0]
    raise ValueError("No Conv2d layer found")

class BasicBlock(Module):
    """
    A Basic Block for ResNet.
    """
    expansion = 1

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            stride: int = 1,
            downsample: Module = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.batchnorm1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels * BasicBlock.expansion,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.batchnorm2 = nn.BatchNorm2d(out_channels * BasicBlock.expansion)
        self.downsample = downsample