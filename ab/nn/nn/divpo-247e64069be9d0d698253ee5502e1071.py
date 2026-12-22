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
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1), Block(32, 32, 3, 1, 1, 1))
            # ... repeat Block blocks for 2-4 such blocks per layer ...
            # Final pool and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(512, num_classes)
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0, std=0.01)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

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

# Helper class (inlined for brevity, define if not already defined):
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels * expand_ratio, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * expand_ratio)
        self.act2 = nn.ReLU(inplace=True)
        self.stride = stride
        self.expand_ratio = expand_ratio
        if self.expand_ratio != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * expand_ratio, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels * expand_ratio)
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.act2(self.bn2(self.conv2(out)))
        if self.expand_ratio != 1:
            x = self.skip(x)
        out = out + x
        return out

# Calculate the total number of parameters
def calculate_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Target parameter count
target_params = 500000

# Design principles:
# - Keep memory usage low to prevent OOM during training.
# - Optimize for fast average forward time.
# - Use standard layers only, no pretrained blocks.
# - Within parameter limit and latency budget, design for fast average forward time.

# Auto-generated diagram that must be implemented:
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        super().__init__()
        self.conv = nn.Sequential(
            # Expand
            nn.Conv2d(in_channels, in_channels * expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size, stride, padding, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Project
            nn.Conv2d(in_channels * expand_ratio, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.input_channels == in_channels
        self.output_channels == out_channels
        if expand_ratio != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        out = self.conv(x)
        skip = self.skip(x)
        out = out + skip
        return out

# Diagamatically designed inverted residual block (may not be unique):
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expand_ratio = expand_ratio
        self.stride = stride
        self.conv = nn.Sequential(
            # Expand
            nn.Conv2d(in_channels, in_channels * expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size, stride, padding, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Project
            nn.Conv2d(in_channels * expand_ratio, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.input_channels == in_channels
        self.output_channels == out_channels
        if expand_ratio != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        out = self.conv(x)
        skip = self.skip(x)
        out = out + skip
        return