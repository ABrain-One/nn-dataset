import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.block(x)
        out += self.downsample(x)
        out = nn.ReLU(inplace=True)(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.in_channels = 64
        self.depth = 2
        self.block = Block

        self.layer0 = nn.Sequential(
            nn.Conv2d(in_channels, self.in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU(inplace=True)
        )
        self.layer1 = self.build_layers(self.in_channels, self.in_channels, 2, stride=2)

        self.classifier = nn.Linear(self.in_channels, num_classes)

    def build_layers(self, in_channels, out_channels, blocks, stride=1):
        layers = [self.block(in_channels, out_channels, stride)]
        for _ in range(blocks - 1):
            layers.append(self.block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=0.0005
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

class SimpleGatedActivation(nn.Module):
    def __init__(self):
        super(SimpleGatedActivation, self).__init__()

    def forward(self, x):
        return torch.sigmoid(x)

class SimpleGate(nn.Module):
    def __init__(self):
        super(SimpleGate, self).__init__()
        self.sigmoid = SimpleGatedActivation()

    def forward(self, x):
        x_size = x.size()
        x = torch.sigmoid(x)
        x = x.view(-1, x_size[2] * x_size[3])
        return x

class AttentionBlock(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(AttentionBlock, self).__init__()
        self.channels = channels
        self.reduction = reduction
        self.kernel_size = kernel_size
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.conv_extract = nn.Conv2d(self.channels, self.channels // self.reduction, 1)
        self.conv_expand = nn.Conv2d(self.channels // self.reduction, self.channels, 1)
        self.simple_gate = SimpleGate()

    def forward(self, x):
        x_size = x.size()
        x_channel_reduce = self.conv_extract(x)
        x_channel_reduce = self.simple_gate(x_channel_reduce)
        x_channel_reduce = self.conv_expand(x_channel_reduce)
        x_channel_reduce = x_channel_reduce.view(-1, self.channels, 1, 1)
        x_channel_reduce = x.new_zeros(x_channel_reduce.size())
        x_channel_reduce = x_channel_reduce.expand_as(x)
        x_residual = x + x_channel_reduce
        x_residual = self.conv_spatial(x_residual)
        x_residual = x_residual.view(-1, self.channels, x_size[2], x_size[3])
        x_residual = self.simple_gate(x_residual)
        return x + x_residual

class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channel, channel // reduction, bias=False),
                                nn.ReLU(inplace=True),
                                nn.Linear(channel // reduction, channel, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        out = self.sigmoid(avg_out + max_out)
        return out.unsqueeze(2).unsqueeze(3).expand_as(x)

class CBAM(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(channel, reduction)
        self.sa = AttentionBlock(channel, reduction)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride, downsample=None):
        super(Bottleneck, self).__init__()
        mid_channels = out_channels // 4
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self