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
            # ... repeat patterns up to --->
            # block(prev_out_channels, prev_out_channels, 3, 1, 1)
            # ... then average pool to --->
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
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
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Edge-friendly inverted residual block (simplified for brevity)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.identity = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            # Expand
            nn.Conv2d(in_channels, mid_channels * expand_ratio, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(mid_channels * expand_ratio, mid_channels * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=mid_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Project
            nn.Conv2d(mid_channels * expand_ratio, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.identity:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Generate the complete model
class Design10_Net(Net):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(in_shape, out_shape, prm, device)
        # EfficientNet-like inverted residual blocks (simplified for brevity)
        # Example block structure:
        # block(in_channels, mid_channels, 3, 1, 1),
        # block(mid_channels, out_channels, 3, 2, 1),
        # ... repeat as needed ...
        # ... then average pool to ...
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            # Inverted residual blocks (simplified for brevity)
            InvertedResidual(32, 32, 32, 1, 1),
            InvertedResidual(32, 32, 32, 2, 1),
            # ... repeat patterns as needed ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten()
        )
        self.layers = nn.Sequential(
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU6(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, out_shape[0])
        )

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay', 'dropout'}