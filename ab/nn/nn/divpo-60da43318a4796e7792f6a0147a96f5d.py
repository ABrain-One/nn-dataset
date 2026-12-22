import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. block(in_channels, mid_channels, 3, 1, 1),
            #      block(mid_channels, out_channels, 3, 2, 1),
            # ... repeat blocks until param count is <= 500000
            # Final adaptive average pool and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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

# Inline helper for an example inverted residual block (to be optimized):
def block(in_channels, out_channels, kernel_size, stride, padding):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

# Target parameter count: <= 500000
# Analyze the given resource bounds and construct an equivalent model
# with the same input shape (in_shape) and output shape (out_shape).
# The resulting model's total parameter count MUST BE <= 500000.
# NOTE: You may NOT use any of the following blocks:
#        GlobalAveragePooling, MaxPool2x2, MaxPool3x3, AvgPool2x2, AvgPool3x3
#        DilConv (you may define it if you use it, but it MUST be defined inside the Net class)
#        Res2, Res3, Res4, Res5 (you may define a single one of these if you use it)
#        InvertedResidual (you may NOT define it, as it is part of the inverted residual block example)
# Use only standard layers available inside the given import scope:
# torch.nn.* (e.g. nn.Conv2d, nn.BatchNorm2d, nn.ReLU, etc.)

# The resulting model should have the following structure:
# Net (class, which inherits from torch.nn.Module)
# - __init__: (given)
# - forward: (given)
# - train_setup: (given)
# - learn: (given)
# - stem: first part of the model ( convolutional layers only)
# - layers: second part of the model ( linear / convolutional layers only)
# - use the given in_shape to derive the first conv's input channels (see above instruction)
# - parameter count MUST NOT EXCEED the given limit (500000)
# - ALL exported layers SHOULD be part of the Net class (no helper classes like Block, DilConv, etc.)