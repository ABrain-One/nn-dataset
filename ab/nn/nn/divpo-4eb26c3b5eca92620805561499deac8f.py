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
            # e.g. block(in_channels, mid_channels, 3, 1, 1)
            # ... repeat 3-5 times with different in_channels and mid_channels ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            # Dropout (if prm['dropout'] is provided in prm)
            (nn.Dropout(p=prm.get('dropout', 0.4)) if 'dropout' in prm else nn.Sequential()),
            nn.Linear(512, num_classes)
        )
        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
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

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

# Edge-friendly inverted residual block (simplified example, may need tuning)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.conv = nn.Sequential(
            # Expansion phase
            nn.Conv2d(in_channels, mid_channels * expand_ratio, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Depthwise conv
            nn.Conv2d(mid_channels * expand_ratio, mid_channels * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=mid_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Projection phase
            nn.Conv2d(mid_channels * expand_ratio, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.stride == 1:
            return x + self.conv(x)
        else:
            return self.conv(x) + self.shortcut(x)

# Since the actual structure of the model is unknown, the following is a simplified example of an inverted residual block.
# You may need to adjust the block structure, layer dimensions, and hyperparameters for edge-compatibility and parameter count constraints.