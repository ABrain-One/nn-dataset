import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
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
            # ... (repeat InvertedResidual blocks as needed)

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
            weight_decay=prm.get('weight_decay', 0.0005)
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
    def __init__(self, in_channels, out_channels, stride, expand_ratio, out_channels_red):
        super().__init__()
        self.stride = stride
        self.out_channels_red = out_channels_red
        self.conv = nn.Sequential(
            # Expansion phase
            nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU(inplace=True),
            # Depthwise conv
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU(inplace=True),
            # Projection phase
            nn.Conv2d(in_channels * expand_ratio, out_channels_red, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels_red)
        )

        self.skip = nn.Sequential()
        if stride == 1 and in_channels == out_channels_red:
            self.skip = nn.Identity()

    def forward(self, x):
        if self.stride == 1 and self.in_channels == self.out_channels_red:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Edge-friendly latency budget: optimize for parameters and ensure FastRCNNAdaptivePooling
# Design principles:
# 1. Keep the number of layers to a minimum (e.g., <= 16).
# 2. Use InvertedResidual blocks for efficiency.
# 3. Use FastRCNNAdaptivePooling for reduced spatial size before classification.

# Calculated budgeted parameters: <= 500000

### Example of valid parameter count (calculate before implementing):
# 32 (Net)
# - 32 (stem Sequential)
# -- 32 (0 Conv2d)
# -- 32 (1 BatchNorm2d)
# -- 32 (2 ReLU)
# - 32 (layers Sequential)
# -- 32 (0 FastRCNNAdaptivePooling)
# -- 32 (11 InvertedResidual)
# --- 32 (each InvertedResidual)
# ---- 32 (conv Sequential)
# ------ 32 (0 Conv2d expand)
# ------ 32 (1 BatchNorm2d expand)
# ------ 32 (2 ReLU expand)
# ------ 32 (0 Conv2d depthwise)
# ------ 32 (1 BatchNorm2d depthwise)
# ------ 32 (2 ReLU depthwise)
# ------ 32 (0 Conv2d project)
# ------ 32 (1 BatchNorm2d project)
# --- 32 (skip Identity)
# Total: 500,032

# Design the neural network below.