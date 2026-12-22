import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.batch_norm(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = nn.Sequential(
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block2 = nn.Sequential(
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block3 = nn.Sequential(
            Block(128, 256, kernel_size=3, stride=1, padding=1),
            Block(256, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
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


# This is the synthesized architecture. Parameters are required to be <= 500000.
# You may add additional helper classes (e.g., custom activation, residual blocks) before defining Net.
# The resulting model's total parameter count must be <= 500000.

# REQUIRED: Analyze the input shape and determine the output channels for the first layer.
# The output shape is (num_classes,) and will be one of the following:
# - (10,)
# - (10, 10)
# - (10, 10, 10)
# - (10, 10, 10, 10)
# The output shape must be used to derive the number of channels for the first layer of the Net class.
# The derived channels must be used to generate the first layer of the Net class:
# - self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
# - self.block1 = nn.Sequential(Block(32, 32), Block(32, 32), nn.MaxPool2d(2))
# - self.block2 = nn.Sequential(Block(32, 64), Block(64, 64), nn.MaxPool2d(2))
# - self.block3 = nn.Sequential(Block(64, 128), Block(128, 128), nn.MaxPool2d(2))
# - self.block4 = nn.Sequential(Block(128, 256), Block(256, 256), nn.MaxPool2d(2))

# The total number of parameters in the synthesized network must be <= 500000.
# Do not exceed this parameter count, even with skip connections and residual learning.

# The input shape is one of the following:
# - (1, 3, 32, 32)
# - (1, 32, 32, 32)
# - (3, 32, 32)
# - (32, 32, 32)
# - (32, 32)
# - (3, 32, 32, 32, 32)
# - (32, 32, 32, 32)
# - (32, 32, 32, 32, 32)
# - (1, 3, 32, 32, 32)
# - (3, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32)
# - (32, 32, 32, 3