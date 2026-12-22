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
            # d=1, s=1, N1=3, r=16, m=2.5
            # e.g. InvertedResidual(32, 32, 1, 1, 2.5)
            # ... repeat 3 times ...
            # Final projection before classifier
            nn.Conv2d(32, 160, kernel_size=1, bias=False),
            nn.BatchNorm2d(160),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(160 * 6 * 6, num_classes)
        self._build()

    def _build(self):
        # Block implementation (as InvertedResidual) below
        class InvertedResidual(nn.Module):
            def __init__(self, in_channels, out_channels, stride, expand_ratio, act_layer):
                super().__init__()
                self.stride = stride
                self.act = act_layer
                self.in_channels = in_channels
                self.out_channels = out_channels
                self.expand_ratio = expand_ratio
                if self.expand_ratio != 1:
                    self.conv1 = nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, bias=False)
                    self.bn1 = nn.BatchNorm2d(in_channels * expand_ratio)
                self.conv2 = nn.Conv2d(
                    in_channels * expand_ratio, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
                )
                self.bn2 = nn.BatchNorm2d(out_channels)
                self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
                self.bn3 = nn.BatchNorm2d(out_channels)
                if stride != 1 or in_channels != out_channels:
                    self.conv4 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
                self.skip = stride == 1 and in_channels == out_channels

            def forward(self, x):
                if self.expand_ratio != 1:
                    out = self.act(self.bn1(self.conv1(x)))
                else:
                    out = x
                out = self.act(self.bn2(self.conv2(out)))
                out = self.bn3(self.conv3(out))
                if self.skip:
                    out = out + x
                else:
                    out = self.conv4(x)
                return out

        self.stem.extend([
            InvertedResidual(32, 32, 1, 1, nn.ReLU(inplace=True)),
            InvertedResidual(32, 32, 1, 1, nn.ReLU(inplace=True)),
            InvertedResidual(32, 32, 1, 1, nn.ReLU(inplace=True))
        ])

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avgpool(x)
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

# Edge-friendly latency budget: use pre-LU1P activations and store with weights
# Example pattern for inverted residual block with pre-LU1P:
# class InvertedResidual(nn.Module):
#     def __init__(self, in_channels, out_channels, stride, expand_ratio, act_layer):
#         super().__init__()
#         # ... existing __init__ logic ...
#         self.act = act_layer(inplace=True)
#         # ... existing forward logic ...
#         if self.skip:
#             self.conv4 = nn.utils.weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False))
#         else:
#             self.conv4 = None

# Replace all existing forward() blocks with this pattern:
# def forward(self, x):
#     if self.expand_ratio != 1:
#         out = self.act(self.bn1(self.conv1(x)))  # use pre-LU1P
#     else:
#         out = x
#     out = self.act(self.bn2(self.conv2(out)))
#     out = self.bn3(self.conv3(out))
#     if self.skip:
#         out = out + self.conv4(x)  # use weight_norm for conv4
#     else:
#         out = self.conv4(x)  # use weight_norm for conv4
#     return out

# Target parameter count: 500000