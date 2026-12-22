import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def make_divisible(v, divisor=8, min_value=None):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

def round_channels_to_multiple_of_8(v):
    return make_divisible(v, divisor=8)

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, groups=1):
        super(Block, self).__init__()
        hidden_dim = round_channels_to_multiple_of_8(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        if expand_ratio > 1:
            self.conv = nn.Sequential(
                # pw
                ConvBNReLU(in_channels, hidden_dim, kernel_size=1, groups=groups),
                # dw
                ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
                # pw-linear
                nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.conv = ConvBNReLU(in_channels, out_channels, stride=stride, groups=groups)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.in_channels = 32  # The number of input channels for the first convolutional layer
        self.num_classes = num_classes
        self.features = self.build_features(in_channels, self.in_channels, prm)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.in_channels, num_classes)
        self.prm = prm

    def build_features(self, in_channels, out_channels, prm):
        layers = []
        layers += [
            Block(in_channels, out_channels, stride=2, expand_ratio=1),
            Block(out_channels, out_channels, stride=1, expand_ratio=2),
            Block(out_channels, out_channels, stride=1, expand_ratio=4),
            Block(out_channels, out_channels, stride=1, expand_ratio=4),
            Block(out_channels, out_channels, stride=1, expand_ratio=2),
            Block(out_channels, out_channels, stride=1, expand_ratio=4),
        ]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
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