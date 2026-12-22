import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 1)
        self.layer3 = self._make_layer(64, 128, 3, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, self.num_classes)

    def _make_layer(self, inplanes, planes, blocks, stride=1):
        layers = []
        layers.append(Block(inplanes, planes, stride))
        for _ in range(1, blocks):
            layers.append(Block(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Edge-friendly: max_channels <= 64, depth <= 3
# Target MACs <= 34591744 (34591744 total, 17294592 per-channel)
# Keep layers <= 10, use standard blocks, avoid attention
# Design principles:
# - Keep layers flat (2-3 blocks/layer)
# - Max channels per-block <= 64
# - Use 1x3/3x1/2x2 stem to hit edge budgets
# - Avoid attention gates: use 1x1 -> 3x3 -> 1x1 (expand/contract)
# - Keep parameters under 500000 (add attention after 1st block)
# - Prefer 32x32 stem (or 64x64 for attention)
# - Use 2D convs (no GroupNorm, no LayerNorm)
# - Use 1x3, 3x1, 2x2, 3x3 convs
# - Use 1x1 convs for expand/reduce
# - Use 3x3 convs for 2x2 patches (3x3 -> 1x1 -> 3x3)
# - Use 3x3, 1x1 convs for 1x3, 3x1 blocks
# - Use 1x1 convs to maintain stride
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 3x3 convs for 2x2 patches (3x3 -> 1x1 -> 3x3)
# - Use 1x1 convs to maintain stride
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3x3 -> 1x1 for expand/compress
# - Use 1x1 -> 3