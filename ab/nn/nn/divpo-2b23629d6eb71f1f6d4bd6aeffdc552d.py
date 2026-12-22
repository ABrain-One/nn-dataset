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
            Block(32, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Edge-friendly latency budget allows pre-norm and residual skip
# Optimize for fewer MACs, smaller model size, and efficient early exit

# Design principles:
# 1. Keep the number of parameters below 500000.
# 2. Prioritize spatial reduction over channel expansion.
# 3. Use pre-norm blocks (weight_norm, LayerNorm, or RMSNorm).
# 4. Include residual connections (e.g., shortcut from conv1 to conv2).
# 5. Optimize for early exits (e.g., Squeeze-and-Excitation modules).

# Suggested layer combinations:
# - Primary blocks: Conv-BN-ReLU, optionally with SE blocks.
# - Skip connections: conv1x1 -> Conv-BN-ReLU -> conv1x1.
# - Normalization: weight_norm (for pre-norm blocks), LayerNorm, RMSNorm.
# - Efficient downsampling: 3x3 stride=2 -> 1x1-3x3-1x1 (conv1x1 before each downsample).

# Analyze the design space to create an efficient, edge-friendly block that:
# - Minimizes parameters below 500000.
# - Emphasizes spatial reduction to downsample features.
# - Includes pre-norm blocks with weight_norm, LayerNorm, or RMSNorm.
# - Includes residual connections (conv1 -> conv2).
# - Integrates efficient early exits (SE blocks or similar).

# Generate a unique block design based on the above principles and constraints.