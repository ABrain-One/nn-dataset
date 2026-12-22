import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.layer1 = self.make_layer(Block, 64,  64, 3)
        self.layer2 = self.make_layer(Block, 64, 128, 4, stride=2)
        self.layer3 = self.make_layer(Block, 128, 256, 6, stride=2)
        self.layer4 = self.make_layer(Block, 256, 512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, block, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(block(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, dilation=1, groups=1))
        for i in range(1, blocks):
            layers.append(block(out_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net (params: {sum(p.numel() for p in self.parameters() if p.requires_grad):,} '

# Size and weight constraints:
# Total params <= 500000
# Edge-friendly latency <= 300ms (for inference)
# Target latency: 125ms (half-precision: e.g., all float32 layers to float16)
# Minimize params as much as possible to hit edge limit
# No special hardware considerations, ideal solution is for CPU inference

# Auto-generated specification:
# in_shape: (3, 32, 32)
# out_shape: (100,)
# prm: {'lr': 0.01, 'momentum': 0.9}
# device: cpu

# Derived design constraints:
# Param limit: <= 500000
# Edge-friendly latency target: <= 300ms
# Target float32 to float16 conversion for performance

# Design Ideas:
# - Efficient layer combinations to hit param limit.
# - Fast activation functions (ReLU or FastGELU).
# - MobileNet-style inverted residual blocks for efficiency.
# - Attention mechanisms (e.g., SE blocks or GELU).
# - Layer-norm-based backbone for fast inference.

# Implemented model structure: