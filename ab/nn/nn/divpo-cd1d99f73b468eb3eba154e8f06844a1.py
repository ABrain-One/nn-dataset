import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Slimmable Conv Block """
    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuse_conv_bn_act(self):
        fused_conv = torch.nn.Conv2d(in_channels=self.conv.in_channels,
                                     out_channels=self.conv.out_channels,
                                     kernel_size=self.conv.kernel_size,
                                     stride=self.conv.stride,
                                     padding=self.conv.padding,
                                     dilation=self.conv.dilation,
                                     groups=self.conv.groups,
                                     bias=True).requires_grad_(False)
        fused_conv.weight.data = self.bn.weight.data.view(self.bn.out_channels, 1, 1, 1) / (self.bn.eps + self.bn.running_var.sqrt().view(self.bn.out_channels, 1, 1, 1))
        fused_conv.weight.data *= self.conv.weight.data
        fused_conv.bias.data = self.bn.bias.data - self.bn.weight.data.view(self.bn.out_channels, 1, 1, 1) * self.bn.running_mean.view(self.bn.out_channels, 1, 1, 1) / (self.bn.eps + self.bn.running_var.sqrt().view(self.bn.out_channels, 1, 1, 1)) \
            + self.bn.bias.data
        fused_conv.bias.data += self.conv.bias.data if self.conv.bias is not None else 0
        return fused_conv


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 2, 2),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 2, 2),
            Block(128, 128),
            Block(128, 128),
            nn.MaxPool2d(2, 2),
        )

        # Channel expansion
        channel_exp_ratio = 2
        self.channel_exp = nn.Sequential(
            Block(128, 128 * channel_exp_ratio, 2, 2),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio),
        )

        # MobileNet-like inverted residual blocks
        self.bottleneck = nn.Sequential(
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 2),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 1),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 1),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 1),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 1),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 1),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 1),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 1),
            Block(128 * channel_exp_ratio, 128 * channel_exp_ratio, 1, 1),
        )

        # Global average pooling and classifier
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128 * channel_exp_ratio, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.channel_exp(x)
        x = self.bottleneck(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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