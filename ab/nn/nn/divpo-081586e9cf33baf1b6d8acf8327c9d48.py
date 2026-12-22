import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        hidden_channels = in_channels * expansion
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return nn.functional.relu6(self.bottleneck(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        # Use prm.get('momentum', 0.9) to set optimizer momentum
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, 2),
            Block(32, 32),
            Block(32, 64, 2),
            Block(64, 64),
            Block(64, 128, 2),
            Block(128, 128)
        )
        self.blocks = nn.Sequential(
            Block(128, 128, 2),
            Block(128, 256, 2),
            Block(256, 256),
            Block(256, 256),
            Block(256, 256)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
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

class GroupBlock(nn.Module):
    """
    Block for grouped convolution and depthwise convolution
    """
    def __init__(self, in_channels, out_channels, groups, kernel_size, stride, padding=0):
        super(GroupBlock, self).__init__()
        if groups > 1 and groups % 2 == 0:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

    def forward(self, x):
        return self.conv(x)


class AttentionUnit(nn.Module):
    def __init__(self, channel):
        super(AttentionUnit, self).__init__()
        self.channel_attention = nn.Sequential(
            nn.Linear(channel, channel),
            nn.ReLU(inplace=True),
            nn.Linear(channel, channel)
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.BatchNorm2d(1)
        )

    def forward(self, x):
        b, c, h, w = x.size()
        input_1 = x
        input_2 = x.mean(dim=1, keepdim=True)
        input_2 = self.channel_attention(input_2.view(b, c)).unsqueeze(dim=-1).unsqueeze(dim=-1)
        input_3 = self.spatial_attention(torch.cat([input_1, input_2], dim=1))
        out = x * input_3
        return out

class MobileNetV2(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(MobileNetV2, self).__init__()
        self.input_size = 32
        block = InvertedResidual
        last_channels = 16

        self.features = nn.Sequential(
            conv_3x3_bn(in_channels, 32, stride=2),
            block(32, 16, 1, 1, 16, 1, 1),
            block(16, 24, 2, 6, 24, 2),
            block(24, 32, 3, 6, 32, 2),
            block(32, 64, 4, 6, 48, 2),
            block(64, 96, 3, 6, 96, 1),
            block(96, 160, 3, 6, 160, 2),
            block(160, 320, 1, 6, 320, 1)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, num_classes)

    def _forward_impl(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def forward(self, x):
        return self._forward_impl(x)

class AttentionMobileNetV2(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(AttentionMobileNetV2, self).__init__()
        self.mobilenet = MobileNetV2(in_channels, num_classes)
        self.attention_unit = AttentionUnit(320)

    def forward(self, x):
        x = self.mobilenet(x)
        x = self.attention_unit(x)
        return x

class AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super(AttentionBlock, self).__init__()
        self.query = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))