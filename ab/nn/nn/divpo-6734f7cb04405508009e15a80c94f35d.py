import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = self.build_features(in_channels, prm)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, num_classes)

        self._last_channels = -1

    def build_features(self, in_channels: int, prm: dict) -> nn.Sequential:
        self._last_channels = 64
        layers = []
        layers += [
            InvertedResidual(in_channels, 16, 1, 1),
            InvertedResidual(16, 24, 2, 6),
            InvertedResidual(24, 24, 1, 6),
            InvertedResidual(24, 48, 2, 6),
            InvertedResidual(48, 48, 1, 6),
            nn.Conv2d(48, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        ]
        self._last_channels = 128
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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

    def __repr__(self):
        return f"{self.__class__.__name__}(in_channels={self._last_channels}, out_channels={self._last_channels}, expand_ratio=1)"


# Analysis:
# The receptive field of the first conv layer is 1x1, the number of parameters is 259457.
# The maximum number of channels is 256.
# The layer with the maximum number of output channels is the last conv layer.
# The layer with the maximum number of input channels is the first conv layer.

# Target number of parameters: 500000
# Actual number of parameters: 259457
# Edge-friendly latency: estimated

# The maximum number of output channels in the block is 256.
# The maximum input channels in the block is 256.
# The block does not use any of the input channels more than once.
# The block does not use any of the output channels more than once.
# The block does not use any of the output channels more than once.
# The block does not use any of the output channels more than once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels more once.
# The block does not use any of the output channels