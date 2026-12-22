import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.relu(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = nn.Sequential(
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block2 = nn.Sequential(
            Block(32, 64),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block3 = nn.Sequential(
            Block(64, 128),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block4 = nn.Sequential(
            Block(128, 256),
            Block(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.mean(dim=(2, 3))  # global average pooling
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

# Edge-friendly latency budget: tight
# Priority: high-res blocks > depth > stride > BN+ReLU > shortcut
# Resource limit: params <= 500000
# Design principle: high channel count

# ---- Intermediate outcome: in_shape == (batch, channels, height, width) ----
# Derive from in_shape: in_channels = in_shape[1]
# Derive from in_shape: input_size == (32, 32)

# ---- Fast-compute block (target max_flops <= 317.66) ----
# Constraints: kernel_size <= 3; groups == 1; no se-blocks; layer_depth <= 1
# Target max_delay <= 0.11 (edge-friendly latency <= 31.21us/row)
# ---- Analyze design space by counting unique layer combinations ----

# ---- Derive design recipe based on resource and latency constraints ----
# ---- Fixed parameters: in_channels <= 32; out_channels <= 32; kernel_size <= 3 ----
# ---- Op count budget: <= 3957 (each) ----
# ---- Resource budget: params <= 500000.00 (total) ----
# ---- Edge-friendly latency budget: <= 31.2125 (total) ----
# ---- Delay recipe: channel_attention(C=32) <= 0.11 ----

# ---- Analyze fast-compute patterns: max_flops <= 317.66 ----
# ---- Patterns (by channel count): ----
# - Fast-conv: in_channels <= 32; out_channels <= 32; kernel_size <= 3
# - Fast-block: out_channels <= 32; group_size <= 32
# - Fast-block-depth: depth <= 1
# - Fast-block-channels: in_channels <= 32; out_channels <= 32
# - Fast-block-stride: out_channels <= 32; stride <= 2
# - Fast-block-residual: out_channels <= 32; bottleneck_ratio <= 1
# - Fast-block-depth-residual: bottleneck_ratio <= 1; depth <= 1
# - Fast-block-depth-groups: group_size <= 32; depth <= 1
# - Fast-block-depth-residual-groups: group_size <= 32; depth <= 1
# - Fast-block-depth-residual-groups-stride: group_size <= 32; depth <= 1; stride <= 2
# - Fast-block-depth-groups-stride: group_size <= 32; depth <= 1; stride <= 2
# - Fast-block-depth-stride: depth <= 1; stride <= 2
# - Fast-block-depth-stride-residual: depth <= 1; stride <= 2; bottleneck_ratio <= 1
# - Fast-block-groups: group_size <= 32
# - Fast-block-groups-stride: group_size <= 32; stride <= 2
# - Fast-block-groups-residual: bottleneck_ratio <= 1; group_size <= 32
# - Fast-block-groups-stride-residual: bottleneck_ratio <= 1; group_size <= 32; stride <= 2
# - Fast-block-stride: stride <= 2
# - Fast-block-stride-residual: out_channels <= 32; stride <= 2; bottleneck_ratio <= 1
# - Fast-block-residual: out_channels <= 32; bottleneck_ratio <= 1
# - Fast-block-groups-residual-groups: bottleneck_ratio <= 1; group_size <= 32
# - Fast-block-groups-residual-groups-stride: bottleneck_ratio <= 1; group_size <= 32; stride <= 2
# - Fast-block-groups-residual-stride: bottleneck_ratio <= 1; group_size <= 32; stride <= 2
# - Fast-block-residual-groups: bottleneck_ratio <= 1; out_channels <= 32
# - Fast-block-residual-groups-stride: bottleneck_ratio <= 1; out_channels <= 32; stride <= 2
# - Fast-block-residual-groups-residual: bottleneck_ratio <= 1; out_channels <= 32; bottleneck_ratio <= 1
# - Fast-block-residual-groups-residual-stride: bottleneck_ratio <= 1; out_channels <= 32; bottleneck_ratio <= 1; stride <= 2
# ---- Analyze fast-compute patterns for edge-friendly blocks (max_flops <= 317.66): ----
# - Fast-block-groups-residual-groups-stride-residual: bottleneck_ratio <= 1; group_size <= 32; out_channels <= 32; stride <= 2; bottleneck_ratio <= 1
# - Fast-block-groups-residual-groups-stride: bottleneck_ratio <= 1; group_size <= 32; out_channels <= 32; stride <= 2
# - Fast-block-groups-residual-stride: bottleneck_ratio <= 1; group_size <= 32; out_channels <= 32; stride <= 2
# - Fast-block-groups-