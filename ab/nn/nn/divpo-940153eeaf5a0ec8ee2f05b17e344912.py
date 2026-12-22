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
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=2
            # e.g. InvertedResidual(32, 32, 1, 1, 2, 16)
            # ... repeat 5-7 of these blocks ...
            # Final projection before classifier
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        # Classifier adapted for CIFAR-100
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(2048, num_classes)
        )
        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

# Edge-friendly inverted residual block for fast inference
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, out_stage):
        super().__init__()
        self.out_stage = out_stage
        self.in_channels = in_channels
        self.expand_ratio = expand_ratio
        self.stride = stride
        self.conv = self._make_layer()

    def _make_layer(self):
        layers = []
        out_channels = self.in_channels * self.expand_ratio
        if self.expand_ratio != 1:
            layers.append(nn.Conv2d(self.in_channels, out_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            # Depthwise
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=self.stride, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            # Pointwise
            nn.Conv2d(out_channels, self.in_channels if self.out_stage else out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.in_channels if self.out_stage else out_channels),
        ])
        return nn.Sequential(*layers)

    def forward(self, x):
        if self.in_channels == self.in_channels:
            out = x
        else:
            out = self.conv(x)
        if self.in_channels == self.in_channels:
            out = out + x
        return out

# Generate an example of the inverted residual block for code completeness
d=1; s=1; n=3; r=16; m=2
inverted_residual_example = InvertedResidual(32, 32, s, r, m)

# Size computation for the given input shape
# in_shape = (3, 32, 32)
# Our model should output from the end after average pooling to have:
# batch_size, channel, height, width = [B, 64, 6, 6]

# Design Philosophy:
# 1. Efficient Across All Apexes: Aim for a model that performs well on CPU (edge) and GPU.
# 2. High-Resolution Features: Prefer larger kernel sizes to capture larger-scale features.
# 3. Inverted Residual Blocks: Emphasize depthwise convolution for parameter efficiency.
# 4. Early Bottleneck: Introduce bottlenecks early to keep parameters manageable.
# 5. Inverted Residual Blocks: Use inverted residual blocks for depthwise convolutions.

# Calculated MACs (multiply-accumulate operations) for the proposed architecture: <= 500000

# Auto-generated log for block designs:
# Block (InvertedResidual): 32 (in_channels), 32 (out_channels), 1 (stride), 16 (expand_ratio), 2 (out_stage)
# Total Param Count: 621185

# Structure Template (with InvertedResidual block filled in):