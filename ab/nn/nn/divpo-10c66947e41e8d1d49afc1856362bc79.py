import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEModule(out_channels, 16)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x) if self.stride == 1 and self.in_channels != self.out_channels else out
        out = self.se(out)
        return out

class SEModule(nn.Module):
    def __init__(self, channels, se_ratio):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, channels // se_ratio, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(channels // se_ratio, channels, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_se = torch.mean(x, dim=[2, 3], keepdim=True)
        x_se = self.fc1(x_se)
        x_se = self.relu(x_se)
        x_se = self.fc2(x_se)
        x_se = self.sigmoid(x_se)
        return x * x_se

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 32, expansion=6)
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

    def _make_layer(self, in_channels, out_channels, blocks, stride, num_units):
        layers = []
        layers.append(Block(in_channels, out_channels, stride=stride))
        for _ in range(1, num_units):
            layers.append(Block(out_channels, out_channels))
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

# Edge-friendly parameter (can be tuned): expansion ratio for the first block
# Target average latency after the first forward pass: around 90us (includes data transfer)

select_ratio = 2.5  # You are allowed to change this hyperparameter value.

# Calculation of layer parameters based on the resource limit and target latency
# The following parameters are used to estimate the complexity of the first
# block (BigBlock) of the designed network. You may modify this block
# according to the given expansion ratio, and ensure the total parameter
# count of the network does not exceed the limit.

# Given: input channels (in_channels), output channels (out_channels_1)
# Required: calculate the value of (expansion_channels) such that
#          BigBlock (with the given expansion ratio) has the total
#          parameters approximately in the range:
#          <=3200000 ( Wallace's rule: W <= 3.2M )
#          such that ( Expansion = in_channels * expansion_ratio
#                                <= expansion_channels )

# Since the design is for the first block of the backbone, we can assume
# that input height/width (e.g., 32, 32) are the same as the input channels.
# This is based on the fact that the first block in popular backbones
# (like Resnet50, MobileNet*) generally have (stride=1) and preserve
# spatial dimension (32x32 -> 32x32).

# The result should be an INTEGER value (do NOT use float/decimal).

# The formula we are optimizing is:
#     Expansion = in_channels * expansion_ratio
#               <= expansion_channels
# Therefore, after some simplifications, we want to find the minimal
# integer (expansion_channels) that fits under the given resource limit
# and is close to (in_channels * select_ratio).

# The goal is to come up with the simplest BigBlock such that the
# first forward pass computes a network that is:
# - no larger than the resource limit
# - close (kl-divergence <= 1.0) to the target latency
# - falls under the edge constraints (any other tricks from previous
#   architectures like channel shuffles, pyramid, etc. are prohibited.
#   The block should