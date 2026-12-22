import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=2
            # e.g. InvertedResidual(32, 32, 1, 1, 2, 16)
            # ... replace with your own block design ...

            nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=3
            # e.g. InvertedResidual(128, 128, 1, 1, 3, 16)
            # ... replace with your own block design ...

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Inverted residual blocks
            # d=1, s=1, n=5, r=16, m=4
            # e.g. InvertedResidual(256, 256, 1, 1, 4, 16)
            # ... replace with your own block design ...
        )
        # Global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

# Inline class for inverted residual block
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, num_blocks, resolution_ratio):
        super().__init__()
        self.identity = stride == 1 and in_channels == out_channels
        out_channels = out_channels // resolution_ratio

        channels = in_channels * expand_ratio
        self.conv1 = nn.Conv2d(in_channels, channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.ReLU(inplace=True)

        self.dwconv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=stride, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.act2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.blocks = nn.Sequential(*[self._make_block(channels) for _ in range(num_blocks)])

    def _make_block(self, channels):
        # Placeholder for the actual block implementation
        # This will be replaced with the actual block design
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                # Block implementation details

            def forward(self, x):
                # Block forward pass
                return x
        return Block()

    def forward(self, x):
        if not self.identity:
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.act1(x)

        x = self.dwconv(x)
        x = self.act2(x)

        x = self.conv3(x)
        x = self.bn3(x)

        x = x + self.blocks(x)  # Skip connection
        return x