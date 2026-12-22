import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes, in_shape, dropout_rate=0.0):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.device = in_shape[-1]
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], 1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], 2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], 2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], 2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        layers = []
        layers.append(block(self.in_planes, planes, stride))
        self.in_planes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        return x

class Net(ResNet):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__(
            BasicBlock,
            [2, 2, 2, 2],
            int(out_shape[0]),
            in_shape,
            dropout_rate=prm.get('dropout', 0.0)
        )
        self.device = device

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def learn(self, train_data):
        self.train()
        running_loss = 0.0
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()
        return running_loss / len(train_data)

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay', 'dropout'}

def Conv2dFixedPadding(
    in_channels, out_channels, kernel_size, stride=1, groups=1, bias=False
):
    """Strided 2-D convolution with explicit padding."""
    # The padding argument can either be a string {‘valid’, ‘same’} or a sequence of ints.
    # If a sequence is provided, it is interpreted as two separate values corresponding to the
    # height and width dimensions of the image to be padded before being passed to convolution.
    assert kernel_size % 2 == 1
    padding = (kernel_size - 1) // 2
    return nn.Conv2d(
        in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=bias
    )

class SplitInput(nn.Module):
    def __init__(self):
        super(SplitInput, self).__init__()

    def forward(self, x):
        return x, x

class MixedConv2d(nn.Module):
    """Mixed Convolution Layer.
    Fusion of several different types of convolutions into one module.
    """

    def __init__(self, in_channels_list, out_channels, kernel_size_list):
        super(MixedConv2d, self).__init__()
        assert len(in_channels_list) == len(kernel_size_list)
        total_out_channels = 0
        self.convs = nn.ModuleList([])
        for in_c, k in zip(in_channels_list, kernel_size_list):
            self.convs.append(
                Conv2dFixedPadding(
                    in_c, out_channels // 2, max(k, 1), stride=1, groups=1, bias=False
                )
            )
            total_out_channels += out_channels // 2
        self.total_out_channels = total_out_channels

    def forward(self, x):
        return torch.cat([conv(x[:, i : i + 1, :, :]) for conv, i in zip(self.convs, range(x.size(1)))], dim=1)

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            # pw
            layers.append(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False)
            )  # noqa
            layers.append(nn.BatchNorm2d(hidden_dim))  # noqa
            layers.append(nn.ReLU6(inplace=True))  # noqa
        layers.extend(
            [
                # dw
                nn.Conv2d(
                    hidden_dim,
                    hidden_dim,
                    3,
                    stride,
                    1,
                    groups=hidden_dim,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_dim),  # noqa
                nn.ReLU6(inplace=True),  # noqa
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),  # noqa
            ]
        )
        self.features = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.features(x)
        else:
            return self.features(x)

class MobileNetV2(nn.Module):
    def __init__(self, num_classes=1000):
        super(MobileNetV2, self).__init__()
        self.interverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        self._features = [nn.Conv2d(3, 32, 3, 2, 1, bias=False)]
        self._features += [nn.BatchNorm2d(32), nn.ReLU6(inplace=True)]

        self._features += [SplitInput()]
        self.in_channels