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
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. block(in_channels, mid_channels, 3, 1, 1),
            #      block(in_channels, out_channels, 3, 2, 1),
            # ... repeat around 5-7 times ...
            # No group norm or se blocks, keep params below 500K
            nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # Example middle block (replace with actual block implementation):
            # block(128, 128, 3, 1, 1),
            # ... 5-7 more like this ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )
        self.to(device)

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

# Example inverted residual block (for structure only, not part of actual design):
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.conv = nn.Sequential(
            # Pointwise convolution for channel expansion
            nn.Conv2d(in_channels, mid_channels * expand_ratio, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU(inplace=True),
            # Depthwise convolution for feature extraction
            nn.Conv2d(mid_channels * expand_ratio, mid_channels * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=mid_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU(inplace=True),
            # Pointwise convolution for channel reduction
            nn.Conv2d(mid_channels * expand_ratio, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential() if in_channels == out_channels and stride == 1 else \
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.stride == 1:
            out = x + self.conv(x)
        else:
            out = self.conv(x)
        out = out + self.shortcut(x) if self.stride == 1 else out
        return self.act(out)