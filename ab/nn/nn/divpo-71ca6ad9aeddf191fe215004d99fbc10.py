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
            # ... repeat 3-5 times with different in_channels and mid_channels
            # Final projection before classifier
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # ... more blocks ...
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

# Inline helper class for an inverted residual block (e.g., used in MobileNetV3)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, mid_channels, kernel_size, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        out_channels = in_channels * expand_ratio
        self.conv = nn.Sequential(
            # pointwise conv
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            # depthwise conv
            nn.Conv2d(out_channels, out_channels, kernel_size, stride, 0, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            # pointwise conv
            nn.Conv2d(out_channels, in_channels * stride if stride != 1 else in_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * stride if stride != 1 else in_channels)
        )
        self.shortcut = nn.Sequential() if stride == 1 and in_channels == in_channels * expand_ratio else \
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels * stride if stride != 1 else in_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(in_channels * stride if stride != 1 else in_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        res = self.shortcut(x)
        out = out + res if self.stride == 1 else out
        return out