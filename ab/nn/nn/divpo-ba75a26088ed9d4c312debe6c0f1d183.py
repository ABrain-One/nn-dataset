import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        self._in_channels = inp
        self._out_channels = oup

        hidden_dim = round(inp * expand_ratio)
        self._expand_ratio = expand_ratio

        if self._expand_ratio != 1:
            self._conv1 = nn.Conv2d(self._in_channels, hidden_dim, kernel_size=1, stride=1, padding=0)
            self._bn1 = nn.BatchNorm2d(hidden_dim)
        else:
            self._conv1 = None
        self._conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1)
        self._bn2 = nn.BatchNorm2d(hidden_dim)
        self._conv3 = nn.Conv2d(hidden_dim, self._out_channels, kernel_size=1, stride=1, padding=0)
        self._bn3 = nn.BatchNorm2d(self._out_channels)

    def forward(self, x):
        if self._expand_ratio != 1:
            if self._conv1 is not None:
                out = self._bn1(self._conv1(x))
            else:
                out = x
        else:
            out = x
        out = nn.functional.relu6(out, inplace=True)
        out = self._bn2(self._conv2(out))
        out = nn.functional.relu6(out, inplace=True)
        out = self._bn3(self._conv3(out))
        if self.use_res_connect:
            out = out + x
        return out

class MobileNetV2(nn.Module):
    def __init__(self, num_classes=100, width_mult=1.0, inverted_residual_setting=None, round_nearest=8):
        super(MobileNetV2, self).__init__()

        input_channel = 32
        last_channel = 1280

        if inverted_residual_setting is None:
            inverted_residual_setting = [
                # t, c, n, s
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 160, 3, 2],
                [6, 320, 1, 1],
            ]

        # building first layer
        input_channel = _make_divisible(input_channel * width_mult, round_nearest)
        self.last_channel = _make_divisible(last_channel * max(1.0, width_mult), round_nearest)
        features = [ConvBNReLU(3, input_channel, stride=2, norm_layer=nn.BatchNorm2d)]
        # building inverted residual blocks
        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel, output_channel, stride, expand_ratio=t))
                input_channel = output_channel
        # building last several layers
        features.append(ConvBNReLU(input_channel, self.last_channel, kernel_size=1))
        # make it nn.Sequential
        self.features = nn.Sequential(*features)

        # building classifier
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.last_channel, num_classes),
        )

        # weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def _forward_impl(self, x):
        # This exists since TorchScript doesn't support inheritance, a workaround is used in forward()
        x = self.features(x)
        # Cannot use "squeeze" as inference and training is operator-agnostic
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def forward(self, x):
        return self._forward_impl(x)


def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, padding=None, groups=1, norm_layer=None):
        super(ConvBNReLU, self).__init__()
        if padding is None:
            padding = kernel_size // 2
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = norm_layer(out_planes)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


def supported_hyperparameters():
    return {'lr', 'momentum'}


class Net(torch.nn.Module):

    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.model = MobileNetV2(num_classes=out_shape[0], width_mult=0.75)
        self.learning_rate = 0.001
        self.momentum = 0.9
        self.hyperparameters = {'lr': 0.001, 'momentum': 0.9}
        self.in_channels = in_shape[1]

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])
        self.criterion = torch.nn.CrossEntropyLoss()
        self.to(self.device)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()