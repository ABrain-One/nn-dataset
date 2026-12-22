import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# This is a shared Block class from previous submissions (optimized for 
# efficiency with channels-last memory layout). You'll need to convert
# channels-first to channels-last in all forward() methods to use it.
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, block_size=3, act=True):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=block_size, stride=1, padding=block_size//2, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True) if act else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, block_size=5),
            nn.MaxPool2d(2, 2),
            Block(64, 128, block_size=7),
            nn.MaxPool2d(2, 2),
            Block(128, 256, block_size=9),
            Block(256, 256, block_size=11),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 1024)
        )
        self.classifier = nn.Linear(1024, num_classes)
        self._initialize_weights(self.stem)

    def _initialize_weights(self, module):
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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

# In this design, we focus on creating a highly efficient and compact model that still maintains a high level of accuracy.
# The key to achieving this balance is in the design of the stem and block layers, which we will now explore.
# The goal is to create a model that processes channels-first (batch, channels, height, width) input in a memory-efficient manner.
# We aim to maximize the number of 3x3 convolutions (preferably more than 3 unique kernel sizes) and employ groups to keep the number of parameters below 500000.
# The block size is the kernel_size for the first convolution in each block. It should be 3, 5, 7, or 9.
# The block should process channels-last (batch, height, width, channels) input and return channels-last output.
# Each block should have at least 2 convolutions (e.g., one 3x3 followed by one 1x1 convolution).
# Please design the block and ensure that the total parameter count is below 500000.

# Due to the channels-first input requirement, the design should be built around a strategy to convert to channels-last within the block.
# The block should be as efficient as possible with the given memory layout, while also following the kernel size constraints above.
# If possible, create a block with a mix of groups and single-group convolutions that uses as many unique kernel sizes as possible within the block.

# Good luck with your design!