import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 96, stride=2),
            Block(96, 96),
            Block(96, 160, stride=2),
            Block(160, 160),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(160, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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


class Block(nn.Module):
    _version = 2
    __constants__ = ['stride', 'dilation']

    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super().__init__()
        self.stride = stride
        self.dilation = dilation

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.stride == 1:
            out = x + self.block(x)
        else:
            out = self.block(x)
        return out


class EdgeBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)


class EdgeConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.lateral_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.edge_block = EdgeBlock(out_channels, out_channels, stride=1, dilation=1)

        self.down_conv = nn.Conv2d(2 * out_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        bottleneck = self.bottleneck(x)
        lateral_conv = self.lateral_conv(x)
        edge_block = self.edge_block(lateral_conv)
        edge_block = nn.functional.interpolate(edge_block, size=bottleneck.shape[2:], mode='bilinear', align_corners=False)
        out = self.down_conv(torch.cat([bottleneck, edge_block], dim=1))
        return out


class EdgeBlock_b0(EdgeBlock):
    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super().__init__(in_channels, out_channels, stride=stride, dilation=dilation)


class EdgeConv_b0(EdgeConv):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels)
        self.edge_block = EdgeBlock_b0(out_channels, out_channels, stride=1, dilation=1)


class Block_b0(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)


class EdgeBlock_b1(EdgeBlock):
    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super().__init__(in_channels, out_channels, stride=stride, dilation=dilation)


class EdgeConv_b1(EdgeConv):
    def __init__(self, in_channels, out_channels):
        super().__