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
            # e.g. Block(32, 32, 3, 1, 1), Block(32, 32, 3, 1, 1),
            # ... repeat Block patterns above ...
            # Never repeat module patterns like:
            # nn.Conv2d(32, 32, 3, 1, 1),
            # nn.BatchNorm2d(32),
            # nn.ReLU(inplace=True),
            # Duplicate layer patterns (they slow evaluation):
            # self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)
            # self.bn2 = nn.BatchNorm2d(32)
            # self.act2 = nn.ReLU(inplace=True)
            # ...
            # Final adaptive average pooling and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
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

# Helper class for inverted residual block (if used)
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        super().__init__()
        self.conv = nn.Sequential(
            # pointwise
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            # depthwise
            nn.Conv2d(out_channels, out_channels * expand_ratio, kernel_size, stride, kernel_size // 2, groups=out_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(out_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # pointwise
            nn.Conv2d(out_channels * expand_ratio, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        # skip connection and projection
        self.skip = nn.Sequential()
        if expand_ratio == 1 and in_channels == out_channels and stride == 1:
            self.skip = nn.Sequential()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out += self.skip(x)
        out = self.act(out)
        return out