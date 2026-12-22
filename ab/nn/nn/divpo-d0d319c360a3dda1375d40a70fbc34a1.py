import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage1 = Block(64, 64, stride=1, num_blocks=3, prm=prm)
        self.stage2 = Block(64, 128, stride=2, num_blocks=4, prm=prm)
        self.stage3 = Block(128, 256, stride=2, num_blocks=6, prm=prm)
        self.stage4 = Block(256, 512, stride=2, num_blocks=3, prm=prm)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, num_blocks, prm):
        super().__init__()
        layers = []
        layers += [
            Bottleneck(
                in_channels,
                out_channels,
                stride=stride,
                groups=prm.get('groups', 1),
                expansion=prm.get('expansion', 4),
                se_ratio=prm.get('se_ratio', 0),
            )
        ]
        for _ in range(1, num_blocks):
            layers += [
                Bottleneck(
                    out_channels,
                    out_channels,
                    groups=prm.get('groups', 1),
                    expansion=prm.get('expansion', 4),
                    se_ratio=prm.get('se_ratio', 0),
                )
            ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class Bottleneck(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        groups=1,
        expansion=4,
        se_ratio=0,
    ):
        super(Bottleneck, self).__init__()
        mid_channels = in_channels * expansion
        self.expand_conv = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.depthwise_conv = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.se = SEBlock(mid_channels, se_ratio) if se_ratio > 0 else nn.Identity()
        self.linear_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.out_channels = out_channels
        self.stride = stride
        self.has_residual = stride == 1 and in_channels == out_channels
        self.project = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride > 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        identity = x
        x = self.expand_conv(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.depthwise_conv(x)
        x = self.bn2(x)
        x = nn.functional.relu(x)
        x = self.se(x)
        x = self.linear_conv(x)
        x = self.bn3(x)
        x = x + self.project(identity) if self.has_residual else x
        return x