import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def make_divisible(v, divisor=8, min_value=None, round_limit=.9):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < round_limit * v:
        new_v += divisor
    return new_v

class ConvBnAct(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            groups=1,
            activation=nn.ReLU,
            apply_bn=True,
            apply_act=True,
    ):
        padding = (kernel_size - 1) // 2
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=not apply_bn,
            )
        ]
        if apply_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        if apply_act:
            layers.append(activation())
        super().__init__(*layers)

class DepthwiseSeparableConv(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            expand_ratio=1,
            apply_act=True,
            activation=nn.ReLU,
            apply_bn=True,
    ):
        out_channels_expand = in_channels * expand_ratio
        layers = [
            ConvBnAct(
                in_channels,
                out_channels_expand,
                kernel_size,
                stride,
                groups=in_channels,
                activation=activation,
                apply_bn=apply_bn,
                apply_act=apply_act,
            ),
            ConvBnAct(
                out_channels_expand,
                out_channels,
                kernel_size=1,
                stride=1,
                groups=1,
                activation=activation,
                apply_bn=apply_bn,
                apply_act=apply_act,
            ),
        ]
        super().__init__(*layers)

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, expand_ratio=1):
        super().__init__()
        self.conv = DepthwiseSeparableConv(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            expand_ratio,
            apply_act=True,
            activation=nn.ReLU,
            apply_bn=True,
        )

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            DepthwiseSeparableConv(
                32,
                32,
                kernel_size=3,
                stride=1,
                expand_ratio=1,
                apply_act=True,
                activation=nn.ReLU,
                apply_bn=True,
            ),
            DepthwiseSeparableConv(
                32,
                32,
                kernel_size=3,
                stride=1,
                expand_ratio=1,
                apply_act=True,
                activation=nn.ReLU,
                apply_bn=True,
            ),
        )
        self.layer1 = Block(32, 32, kernel_size=3, stride=1, expand_ratio=1)
        self.layer2 = Block(32, 64, kernel_size=3, stride=2, expand_ratio=1)
        self.layer3 = Block(64, 64, kernel_size=3, stride=1, expand_ratio=1)
        self.layer4 = Block(64, 128, kernel_size=3, stride=2, expand_ratio=1)
        self.layer5 = Block(128, 128, kernel_size=3, stride=1, expand_ratio=1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self.stem_channels = 32

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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