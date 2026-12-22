import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            Block(64, 64, 3),
            Block(64, 64, 3),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return ['lr', 'momentum']



# Proposed Net structure (input)
# in_shape: (3, 32, 32)
# out_shape: (10,)
# prm: {'lr': 0.01, 'momentum': 0.9}
# device: 'cpu'

# Derived constants and layer parameters
in_channels = 3
num_classes = 10

# ---- ResNetV2Block (target) ----
class ResNetV2Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU(inplace=True)
        self.se = nn.Sequential(
            nn.Conv2d(out_channels, out_channels // 16, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels // 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 16, out_channels, kernel_size=1, stride=1, bias=False),
            nn.Sigmoid()
        )
        self.downsample = None
        if stride > 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.act2(out)
        return out

    def fuse_conv_bn(self, conv, bn):
        # Fuse conv and bn
        fused_conv = nn.Conv2d(conv.in_channels, conv.out_channels, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups, bias=True).requires_grad_(False)
        fused_conv.weight = torch.nn.Parameter(conv.weight)
        fused_conv.bias = torch.nn.Parameter(bn.running_mean)
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        fused_conv.weight *= scale.view(-1, 1, 1, 1)
        return fused_conv

    def fuse(self):
        # Fuse the block
        fused_conv = self.fuse_conv_bn(self.conv1, self.bn1)
        self.conv1 = fused_conv
        self.conv2 = self.fuse_conv_bn(self.conv2, self.bn2)
        self.se = nn.Sequential(
            nn.Conv2d(self.conv2.out_channels, self.conv2.out_channels // 16, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(self.conv2.out_channels // 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.conv2.out_channels // 16, self.conv2.out_channels, kernel_size=1, stride=1, bias=False),
            nn.Sigmoid()
        )
        self.act1 = nn.Identity()
        self.act2 = nn.Identity()

        # Remove unneeded blocks
        del self.bn1
        del self.bn2
        if self.downsample is not None:
            del self.downsample
        del self.se

# REQUIRED: Define the complete Net class and its methods below