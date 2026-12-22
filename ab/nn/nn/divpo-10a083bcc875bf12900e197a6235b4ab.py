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
        self.se = SEBlock(out_channels, 16)
        self.skip = (in_channels == out_channels) and (stride == 1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.se(out)

        if self.skip:
            out += x
        out = self.relu(out)
        return out

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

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
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.layer1 = self._make_layer(Block, 256, 512, 3, stride=2)
        self.layer2 = self._make_layer(Block, 512, 1024, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, block, in_channels, out_channels, blocks, stride=1):
        layers = [block(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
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

# Edge-friendly latency budget implies preferring lower complexity and smaller parameter counts.
# The provided resource limits (params <= 500000) suggest we need to keep the model under this limit.
# Given the block structure, we can expect a high complexity due to depth (e.g., 3x ResBlocks + SEBlocks).
# To adhere to the parameter limit, we'll design with a focus on reducing complexity and keeping the total params below the limit.

# Analyze the proposed block structure to estimate parameters:
# - Block (base): 2 * Conv2d (6 params each) + 3 * BatchNorm2d (4 * 2 * (weight, bias)) + 3 * ReLU (1 each) + SEBlock (depends on channel count)
# - SEBlock: 2 * Linear (weight, bias) + 2 * ReLU (1 each)
# - Proposed block depth for each resolution: 3 ResBlocks + 1 SEBlock
# - Let's assume an average parameter count per block (excluding SEBlock in the last block) for estimation:
#   - (6 * 2 + 4 * 2 * 2 + 3) * 3 + 3 (for the last block without SEBlock) + SEBlock params
#   - SEBlock params are function of channel count, so we'll estimate them later.
# - Let's choose a block configuration that meets the parameter count limit with a high complexity for edge-friendliness.
# - We'll use 3x (512 -> 512) ResBlocks + 1x (512 -> 1024) ResBlock with SEBlock for the transition to 256 -> 1024 -> 2048 -> 2048.
# - We'll aim for a total param count below 500000 after architectural optimizations.

# Estimate SEBlock parameters (depends on the number of input channels):
# - SEBlock params = 2 * Linear (weight, bias) + 2 * ReLU (1 each)
# - Let's estimate the channel count for the SEBlock (e.g., 1/4 of the previous block output or the input channel count, whichever is greater):
#   - SEBlock_channels = max(input_channels / 4, SEBlock_channels)
#   - We'll use this to estimate the SEBlock parameter count for each block.

# Now, let's design the network with the above constraints and parameter limit.