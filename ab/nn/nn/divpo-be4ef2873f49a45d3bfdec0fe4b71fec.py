import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.stride = stride
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        out = nn.functional.relu6(self.bn1(self.conv1(x)))
        out = nn.functional.relu6(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.downsample(x) if self.downsample else out
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 32, expansion=6),
        )
        self.layer1 = self._make_layer(Block, 32, 32, 3, stride=1)
        self.layer2 = self._make_layer(Block, 32, 64, 3, stride=2)
        self.layer3 = self._make_layer(Block, 64, 128, 3, stride=2)
        self.layer4 = self._make_layer(Block, 128, 256, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def _make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = [block(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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

# Size and weight budget: 500000 params
# Target average latency on edge devices: tight
# Optimize for fast inference and low memory footprint.

# Analyze the given CIFAR-10 input shape (C, H, W): (3, 32, 32)
# Design a network with the following constraints:
# - Parameters must be <= 500000.
# - Latency budget is "tight" (optimize for fast edge device inference).
# - Use standard PyTorch layers only (no APEX, ECA, or other specialized blocks).
# - Do not use pretrained weights.

# Derive the following design constraints from the input shape and budget:
#   - Max layer width (M channels) <= 32 (given by (3, 32, 32) and stem).
#   - Block expansion factor <= 6 (from the Block constructor).
#   - Max layer height (N x stride 2 blocks) <= 7 (for average path length).
#   - Total layers <= 14 (7x2 for 2D + 7 for 1D bottleneck).

# Design Principles:
#   - Focus on fast pathways and high-resolution feature maps.
#   - Use expansion and reduction blocks for efficiency.
#   - Prefer depth (N) over width (M) to stay below the parameter budget.

# Resource Calculation:
#   - Given params <= 500000, we can fit 3 * (32 + 32 * 6 * 2) * H' * W' <= 500000
#     => H' * W' <= 14440 / (3 * (32 + 32 * 6 * 2)) ~= 20.48
#     => stride 2 blocks (downsample by 2) <= 7 (for path length <= 7 * 2).

# Design Strategy:
#   - Propose an inverted residual block with expansion (e.g., MobileNetV2-style).
#   - Use 3-layer residual units for each block to keep height low.
#   - Balance width and depth to stay within the parameter budget.

# Example Block Design (based on MobileNetV2-style with expansion <= 6):
# Block(in_channels, out_channels, stride=1, expansion=6)
# - in_channels -> (32 -> 192)
# - out_channels -> (32 -> 32, 64 -> 64, 128 -> 128, 256 -> 256, 512 -> 128, 1024 -> 256).

# Target Block Width (M): 32 (given by input and stem).
# Target Block Height (N): 7 (7 stride 2 blocks for average path length <= 7 * 2).
# Total Blocks: 14 (7x2 for 2D + 1 for 1D bottleneck).

# Estimate Parameters for Each Block:
# - Stem + 1 Block (32 -> 32) -> 32 * 3 * 32 * 32 + 32 * 32 = 84480
# - 7 Blocks (32 -> 64, 64 -> 64, 128 -> 128, 128 -> 256, 2