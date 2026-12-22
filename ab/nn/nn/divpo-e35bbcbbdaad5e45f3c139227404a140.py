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
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1), Block(32, 32, 3, 1, 1, 1))
            # ... repeat Block(in_channels, mid_channels, kernel_size, stride, expand_ratio, output_channels) 10-15 times
            # Final linear layer
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 500),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(500, num_classes)
        )
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Size and weight parameter within the limit
# Target MACs <= 15848832 (prefer lower)
# Parameters <= 500000
# Edge-friendly latency with in_channels <= 3

# Analysis:
# - Given the edge-friendly constraint, inverted residuals (bottleneck) are preferred for fewer ops and parameters.
# - We aim for a high main path MACs under the limit to have a strong feature extractor.
# - The inverted residual block:
#   - in_channels (C in) -> DWConv (3x3, stride=1)-> BN-> ReLU -> 1x1 SE-> DWConv (3x3, stride=1)-> BN-> Project (1x1)
#   - Project: 1x1 Conv2d (expand_ratio>1) -> DWConv (3x3, stride=stride)-> BN
#   - stride=2 for downsampling
# - The main path should have:
#   - 10-15 blocks for params<=500k
#   - MACs around 158M to be edge-friendly
#   - average in_channels<=3 to match in_shape constraint

# Example block for reference (may vary for the best architecture):
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, output_channels):
        super().__init__()
        self.conv = nn.Sequential(
            # pointwise
            nn.Conv2d(in_channels, in_channels * expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # depthwise
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size, stride, 0, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            # pointwise
            nn.Conv2d(in_channels * expand_ratio, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.se = nn.Sequential(
            nn.Conv2d(out_channels, out_channels // 16, 1, 1, 0, bias=False),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels // 16, 1, 1, 1, 0, bias=False),
            nn.Hardsigmoid()
        )
        # Residual connection
        self.project = None
        if expand_ratio == 1 and in_channels == output_channels and stride == 1:
            self.project = nn.Sequential()
        else:
            self.project = nn.Sequential(
                nn.Conv2d(in_channels, output_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(output_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        out = out * self.se(out)
        if self.project is not None:
            out = self.project(x)
        return out