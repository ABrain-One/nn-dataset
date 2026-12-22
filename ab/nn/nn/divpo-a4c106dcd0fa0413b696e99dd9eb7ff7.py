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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     Block(32, 32, 1, 3, 1),
            #     Block(32, 64, 3, 3, 2),
            #     Block(64, 64, 1, 3, 1),
            # )
            # ... repeat blocks above for the given parameter count ...
            # Final linear layer
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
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

# Edge-friendly latency optimization suggestions:
# - Use depthwise separable convolutions (e.g., nn.Conv2d(in_channels, in_channels, kernel_size=3, groups=in_channels, padding=1))
# - Employ squeeze-and-excitation blocks (e.g., nn.Sequential(SEBlock(in_channels), nn.Conv2d(in_channels, in_channels, kernel_size=1)))
# - Stick to 3x3 and 5x5 kernels to minimize overhead
# - Utilize inplace operations wherever possible (e.g., nn.ReLU(inplace=True))
# - Experiment with different activation functions and batch norm settings
# - Optimize for memory efficiency by adjusting padding and using output padding

# Auto-generated blocks for inverted residual (used multiple times):
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, out_channels_after):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels * expand_ratio)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.out_channels_after = out_channels_after

    def forward(self, x):
        if self.out_channels_after == 0:
            out = self.act1(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
        else:
            out = self.act1(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = torch.cat((x, out), 1)
        return out

# Example of inverted residual block (repeat for the given parameter count):
Block = type('Block', (nn.Module,), {
    ' __init__': (
        lambda self, in_channels, out_channels, stride, expand_ratio, out_channels_after:
            Block.__init__(self, in_channels, out_channels, stride, expand_ratio, out_channels_after)
    ),
    ' forward': (
        lambda self, x:
            Block.forward(self, x)
    )
})