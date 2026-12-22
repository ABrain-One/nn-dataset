import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.skip = nn.Sequential() if stride == 1 and in_channels == out_channels else nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.skip(x)
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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

# Edge-friendly latency target: ensure operations are basic to reduce RPCs
# Optimize for MACs to hit 500000 params, then size operations:
# - Use stride=1 in blocks to keep MAC count low
# - Choose expansion factors to stay below 6 for first block
# - Use large channels to keep size low
# - Use 3x3 or 1x1 convs to manage size

# Desired block with MAC count:
# Block(in_channels=32, out_channels=32, stride=1, expansion=2) -> MACs ~= 32 * 32 * 3 * 3 * 32 ~= 125824
# Block(in_channels=32, out_channels=32, stride=1, expansion=3) -> MACs ~= 32 * 32 * 3 * 3 * 32 ~= 1769472

# Estimate for Net's total MACs with above block:
# - Stem: 3 * 32 * 32 * 3 * 32 * 2 (repeats) ~= 137684224
# - Classifier (first 2 blocks only for estimate):
#   - Block: 32 * 32 * 3 * 3 * 32 * 2
#   - Conv:   32 * 32 * 32 * 32
#   - Linear: 32 * 32 * 10
# Total MACs ~= 137684224 + 1769472 * 2 + 137684224 + 125824 * 2 + 32 * 32 * 32 * 32 + 32 * 32 * 10
# Total MACs ~= 275368448 + 3538944 + 137684224 + 251648 + 32 * 32 * 32 * 32 + 32 * 32 * 10
# Total params <= 500000 constraints: choose expansion factors and channel counts to hit or stay below this limit.

# Design with expansion<=6 and total params<=500000:
# - Use expansion<=3 for first block (to hit 3538944 MACs)
# - Choose channels to hit 256 * 32 * 32 * 32 + 256 * 32 * 10 <= 500000
# - Rest of the blocks can use expansion<=6 for size control.

# Target MACs: 275368448 + 3538944 + 137684224 + 251648 + 256 * 32 * 32 * 32 + 256 * 32 * 10
# Ensure all ops are 1x1 or 3x3 for RPC count and size control.

# Derive the following parameters based on the budget and constraints:
# - Expansion factor for the first block (expansion_1): 3 or less to hit 3538944 MACs.
# - Output channels for the first block (out_channels_1): choose based on params limit and the above MAC target.
# - Expansion factor for the second block in the classifier (expansion_2): 6 for size control and under the params limit.
# - Output channels for the second block in the classifier (out_channels_2): choose based on params limit and the above MAC target.

# Now, calculate out_channels_1 and out_channels_2 such that they meet the MAC and params constraints.
# The calculation will be based on the target MACs and the given budget.
# The result will be a specific channel count for the first and second blocks of the classifier that meets the performance and size constraints.

# The following code calculates out_channels_1 and out_channels_2:

# Target MACs for the stem and classifier blocks (excluding the last linear layer):
target_macs = 275368448 + 3538944 + 137684224 + 251648

# Desired expansion factor for the first block:
expansion_1 = 3

# Calculate out_channels_1 to hit the target MACs with the first block expansion factor:
# out_channels_1 * 32 * 32 * 3 * 32 <= target_