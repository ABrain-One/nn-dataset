import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True)
        )

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.features = self.build_features(in_shape)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, int(out_shape[0]))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self._last_channels = 64

        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))
        self.dropout2 = nn.Dropout(p=prm.get('dropout', 0.0))
        self.dropout3 = nn.Dropout(p=prm.get('dropout', 0.0))

        self.conv1 = ConvBNReLU(3, 16, kernel_size=3, stride=2, groups=1)
        self.conv2 = ConvBNReLU(16, 32, kernel_size=3, stride=2, groups=1)
        self.conv3 = ConvBNReLU(32, 64, kernel_size=3, stride=2, groups=1)

    def build_features(self, in_shape):
        in_channels = in_shape[1]
        layers = []

        layers += [
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        ]

        layers += [
            ConvBNReLU(16, 32, kernel_size=3, stride=2, groups=1),
            ConvBNReLU(32, 64, kernel_size=3, stride=2, groups=1),
        ]

        self._last_channels = 64
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def _make_divisible(self, v, divisor, min_value=None):
        if min_value is None:
            min_value = divisor
        new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
        # Make sure that round down does not go down by more than 10%.
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v

    def _make_divisible_odd(self, v, divisor):
        return self._make_divisible(v, divisor, min_value=divisor)

    def _make_divisible_even(self, v, divisor):
        return self._make_divisible(v, divisor, min_value=divisor * 2)

    def _depthwise_conv(self, in_channels, out_channels, kernel_size, stride):
        depthwise_channels = in_channels
        if stride == 2:
            in_channels = self._make_divisible_even(in_channels, 8)
            depthwise_channels = in_channels // 2
            out_channels = self._make_divisible_even(out_channels, 8)
        return nn.Sequential(
            nn.Conv2d(in_channels, depthwise_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2,
                      groups=in_channels, bias=False),
            nn.BatchNorm2d(depthwise_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(depthwise_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )

    def _build_depthwise_conv(self, in_channels, out_channels, stride):
        depthwise_conv = self._depthwise_conv(in_channels, out_channels, kernel_size=3, stride=stride)
        return depthwise_conv

    def _build_expand_conv(self, in_channels, out_channels, stride):
        expand_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )
        return expand_conv

    def _build_pointwise_conv(self, in_channels, out_channels, stride):
        pointwise_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )
        return pointwise_conv

    def _build_block(self, in_channels, out_channels, stride, expand_ratio):
        if expand_ratio == 1:
            return nn.Sequential(
                self._build_depthwise_conv(in_channels, out_channels, stride),
                self._build_pointwise_conv(out_channels, out_channels, stride)
            )
        else:
            return nn.Sequential(
                self._build_expand_conv(in_channels, out_channels * expand_ratio, stride),
                self._build_depthwise_conv(out_channels * expand_ratio, out_channels, stride),
                self._build_pointwise_conv(out_channels, out_channels, stride)
            )

    def _build_conv_head(self, in_channels, out_channels, stride):
        block_channels = self._make_divisible(out_channels * 2, 8)
        return self._build_block(in_channels, block_channels, stride, 2)

    def _build_conv_mid(self, in_channels, out_channels, stride):
        block_channels = self._make_divisible(out_channels * 2, 8)
        return self._build_block(in_channels, block_channels, stride, 2)

    def _build_conv_tail(self, in_channels, out_channels, stride):
        block