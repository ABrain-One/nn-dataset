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
            # d=1, s=1, N1=3, m=1
            # e.g. InvertedResidual(32, 32, 3, 1, 1)
            # ... (complete with 5-7 blocks)
            nn.Dropout(p=prm.get('dropout', 0.3)),
            # Final convolution before classification
            nn.Conv2d(32, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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

# Edge-friendly inverted residual block (d=1, s=1)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, t, c):
        super().__init__()
        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(in_channels, in_channels * t, kernel_size, padding=kernel_size // 2, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels * t),
            nn.ReLU(inplace=True),
            # pw-linear
            nn.Conv2d(in_channels * t, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        out += self.shortcut(x)
        out = nn.ReLU(inplace=True)(out)
        return out

# DreamBlock (example)
class DreamBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DreamBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Edge-friendly DreamBlock design (up to 500K params)
# DreamBlock (3x, e.g. DreamBlock(32, 32, 3, 1, 1), avg 38-42 params/block)
# Total params <= 500000
# Example DreamBlock:
# DreamBlock(
#   (conv1): Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False)
#   (bn): BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#   (relu): ReLU(inplace=True)
# )
# InvertedResidual (3-7 blocks, d=1, s=1, m=1)

# Calculated block params (examples):
# - DreamBlock(32, 32, 3, 1, 1): 3 * 32 * 3 + 32 + 32 = 288
# - InvertedResidual(32, 32, 3, 1, 1): (3 * 32 * 3 + 32 + 32) * 3 + 32 + 32 = 864
# Choose params below or equal 500000.