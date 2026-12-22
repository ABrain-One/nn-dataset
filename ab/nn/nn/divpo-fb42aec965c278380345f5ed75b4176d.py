import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(64, 128, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(128, 256, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(256, 512, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Edge-friendly and fast inference checks:
# 1. No batch norm (no forward hooks)
# 2. No inplace ops (prevents potential memory issues)
# 3. No unnecessary transpose
# 4. No if/else inside forward
# 5. No empty blocks (def empty(*args): pass)
# 6. No unused vars (remove all but self, prm, in_shape, out_shape)
# 7. No shape queries (outside forward)

# Design principles:
# 1. Keep it single-branch (no attention, skip, etc.)
# 2. Use pre-norm blocks (norm first)
# 3. Stick to standard PyTorch layers (no GroupNorm, LayerNorm)
# 4. Target edge TPS (very low power inference only)
# 5. Keep it compact (params <= 500000)
# 6. Optimize for fast latency (prefer 1x1s over 3x3s)
# 7. Experiment with layer combinations (e.g., ResNet[50|101|152]-like blocks)
# 8. Test at least 2-3 different block designs (e.g., ResNet, InvertedResidual, or MobileNetv2-like)

# Resource and design guidance:
# - Study the provided example for block and network structure (e.g., ResNetBlock, ResNeXtBlock).
# - Use torchinfo to analyze the block and compute the total params.
# - Optimize for fast inference latency on edge devices.
# - Test different block designs (e.g., ResNet, InvertedResidual, or MobileNetv2-like) for efficiency.
# - Experiment with layer combinations and block designs for efficient feature extraction.
# - The target is to achieve the best single-branch topology with the least parameters.