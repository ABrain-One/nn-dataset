import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.block(x)
        out += self.downsample(identity)
        out = nn.functional.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = nn.ModuleList([
            Block(3, 64),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            Block(256, 512, stride=2)
        ])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, out_shape[0])

    def forward(self, x):
        x = self.blocks[0](x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.blocks[1](x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.blocks[2](x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.blocks[3](x)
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

# A valid model that should be faster than the baseline for this dataset
# (it uses blocks of size [64, 64, 64, 64, 64] instead of [64, 128, 256, 512]).
# The block and downsample classes are here for reference, but they should be used
# to implement a new version of Net (or Blocks) that are not identical to the baseline.
class FastBlock(Block):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__(in_channels, out_channels, stride)
        self.fast_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.fast_block(x)
        out += self.downsample(identity)
        out = nn.functional.relu(out)
        return out

class FastNet(Net):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(in_shape, out_shape, prm, device)
        self.blocks = nn.ModuleList([
            FastBlock(3, 64),
            FastBlock(64, 64, stride=2),
            FastBlock(64, 64, stride=2),
            FastBlock(64, 64, stride=2)
        ])

# Ensure that the following assertion holds by implementing a version of Net
# with blocks of at least 64 neurons (no larger blocks, no skip connections).
# The new blocks should be faster than the baseline by using fewer neurons.
# For example, you could use blocks of size [64, 64, 64, 64, 64] instead of [64, 128, 256, 512].
# You may use the FastBlock class (or equivalent) to implement the new blocks.