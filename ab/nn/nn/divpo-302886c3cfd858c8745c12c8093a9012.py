import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = out + self.downsample(x) if self.downsample else out
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 32, expansion=6),
        )
        self.layer1 = self._make_layer(32, 32, 3, 1, 2)
        self.layer2 = self._make_layer(32, 64, 3, 2, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2, 2)
        self.layer4 = self._make_layer(128, 256, 3, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride, num_repeat):
        strides = [stride] + [1] * (num_repeat - 1)
        layers = []
        for stride in strides:
            layers.append(Block(in_channels, out_channels, stride, expansion=6))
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
        return self.classifier(x)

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

    def get_complexity(self):
        return get_flops(self, input_size=(32, 3, 32, 32))

def get_flops(model, input_size):
    flops = 0
    for layer in model.children():
        if isinstance(layer, (nn.Conv2d, Block)):
            _, _, kH, kW = layer.weight.size()
            batch, in_channels, out_h, out_w = input_size
            flops += kH * kW * in_channels * out_h * out_w
        elif isinstance(layer, nn.Linear):
            flops += layer.in_features * layer.out_features
    return flops

# Calculate the parameter count
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Get the total number of layers
def get_total_layers(model):
    return len(list(model.children()))

# Target parameter count
target_params = 500000

# Design guidelines:
# 1. Focus on high-level patterns (e.g. residual connections, skip connections).
# 2. The provided budget implies that the design should be fast-compute oriented.
# 3. Since the edge constraint is tight, the model should be small-ish to avoid excessive latency.

# Analysis of the CIFAR-10 dataset:
# - Typical shape: (3, 32, 32) or (32, 3, 32, 32) (performs reshape based on in_shape).
# - Natural color spaces are RGB.
# - Transforms may include random crops and flips for robustness.

# Design constraints and guidelines based on the given scenario:
# - Since the input shape can vary (C, H, W vs H, W, C), ensure compatibility with both.
# - The edge constraint is tight, which suggests we should avoid heavy blocks or too many layers.
# - The dataset is small to large (32x32), suggesting we can use high-resolution filters without hurting edge performance.
# - Since no channel multiplier > 1 is given, vanilla convolutions suffice; no attention mechanisms.

# Now generate the neural network architecture based on the analysis and constraints.