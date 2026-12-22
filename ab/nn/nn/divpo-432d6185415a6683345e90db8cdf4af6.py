import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            Block(64, 64),
            nn.MaxPool2d(2, 2)
        )
        self.blocks = nn.Sequential(
            Block(64, 64),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, expand_ratio=2),
            Block(128, 128),
            nn.MaxPool2d(2, 2),
            Block(128, 256, expand_ratio=2),
            Block(256, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 256, expand_ratio=2)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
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

# For the first time, we use the helper class Block that is not yet implemented.
# Your goal is to implement it and use it to create a new architecture for the model.
# The Block class should be a complete implementation of a single block that uses standard layers only.
# Follow the class signature above to create a class called "Block".
# Block should not use any previously defined blocks or models.
# Use only standard PyTorch modules (no nn.Modules we have built as part of the assignment).
# The Block implementation should be NEW and not used anywhere else in the implementation.

# Consider these tips for the efficient architecture:
# - Use pointwise convolutions (1x1 convolutions) to reduce channels.
# - Use grouped convolutions with a group count that is a divisor of both input and output channels.
# - Use DepthwiseSeparable convolutions and/or Squeeze-and-Excite blocks to create efficient channel interactions.
# - Use inverted residual blocks (used in MobileNet) with bottleneck ratio of 4 or 8.
# - Experiment with different expand_ratio values (e.g., 2, 4, 8) for the blocks.
# - Use layer normalization (nn.LayerNorm) or group normalization (nn.GroupNorm) instead of batch normalization.
#   This ensures the block does not use batch normalization.
# - The block should contain an efficient implementation of a single block (e.g., an inverted bottleneck).
# - Consider implementing a block that uses attention mechanisms (e.g., Squeeze-and-Excitation).
# - The total number of parameters should not exceed 500000.
# - The block should be efficient and not include operations like F.interpolate or upsample.