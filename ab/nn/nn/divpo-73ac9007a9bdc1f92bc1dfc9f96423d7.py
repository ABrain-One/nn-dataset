import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Mixed_Conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Mixed_Conv2d, self).__init__()
        self.dw_conv = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pw_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        x = self.dw_conv(x)
        x = self.pw_conv(x)
        return x

class Block(nn.Module):
    def __init__(self, in_channels):
        super(Block, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, 1, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return x + self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.blocks = nn.Sequential(
            Mixed_Conv2d(in_shape[1], 32, 3, 2, 1),
            Block(32),
            nn.MaxPool2d(2, 2),
            Mixed_Conv2d(32, 64, 3, 1, 1),
            Block(64),
            nn.MaxPool2d(2, 2),
            Mixed_Conv2d(64, 128, 3, 1, 1),
            Block(128),
            nn.MaxPool2d(2, 2),
            Mixed_Conv2d(128, 256, 3, 1, 1),
            Block(256),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

    def forward(self, x):
        x = self.blocks(x)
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

# This is the utility function to generate the target network.
# It must take no arguments and return an nn.Module that meets the requirements above.
# The returned object will be created by evaluating it in a "fake" __main__ module.
# The returned object must be an nn.Module and defined in the top-level namespace.
# All the classes that define the blocks must be defined inside the returned closure.
# The whole network must be a class that inherits from nn.Module and defines at least:
#   - _initialize(self, in_shape, out_shape, prm, device)
#   - _forward(self, x)
# The block blocks (e.g. MixBlock, MixStage) may not use any outside imports.
# The entire module must be created inside the closure.
# Examples of similar functions:
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc_segment.fast_segmentation
#   - nnc