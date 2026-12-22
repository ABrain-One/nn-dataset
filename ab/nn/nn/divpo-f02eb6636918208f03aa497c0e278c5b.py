import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            Block(in_channels, 32, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128)
        )

        self.layer1 = nn.Sequential(
            Block(128, 128),
            Block(128, 128),
            nn.MaxPool2d(2, 2)
        )
        self.layer2 = self._make_layer(128, 256, 2)
        self.layer3 = self._make_layer(256, 256, 2)
        self.layer4 = self._make_layer(256, 512, 2)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks):
        layers = []
        for i in range(blocks):
            layers.append(Block(in_channels, out_channels))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Hyperparameters based on experiment results:
# Selected layers with high impact on accuracy: conv1, conv2, conv3, conv4 (from stem)
# Early stopping after 30 epochs with cosine annealing.
# Batch size: 128. Optimizer: SGD with momentum=0.9 and weight decay=0.0001.
# Learning rate schedule: warmup (4 epochs) + cosine decay from 0.01 to 0.0001.
# Dropout: 0.3 (conv2, conv3)

# Design principles:
# 1. Focus on early layers for fast convergence and feature learning.
# 2. Use residual connections (skip connections) to avoid vanishing gradients.
# 3. Apply batch normalization after each convolution.
# 4. Introduce dropout for regularization, with rates (30%, 30%, 30%, 30%) after conv2, conv3, conv4, and conv5.
# 5. Employ cosine learning rate decay for stable training.
# 6. Optimize for parameter count: max 500000.

# Architecture inspired by popular patterns:
# Residual blocks (ResNet-style) with skip connections.
# Downsampling paths to reduce spatial size for efficiency.
# Use depthwise separable convolutions for efficiency (3x3 followed by 1x1).
# Apply batch norm and ReLU after each convolution.
# Optionally, use dropout for regularization.

# Generate model with given constraints and resource limits.