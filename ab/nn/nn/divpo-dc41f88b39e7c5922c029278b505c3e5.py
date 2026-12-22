import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def _make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

class ConvBNAct(nn.Module):
    def __init__(self, inp, oup, kernel, stride, act_type='relu', groups=1):
        super().__init__()
        self.conv = nn.Conv2d(inp, oup, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(oup)
        self.act = nn.ReLU(inplace=True) if act_type == 'relu' else nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class ConvBN(nn.Module):
    def __init__(self, inp, oup, kernel, stride, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(inp, oup, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(oup)

    def forward(self, x):
        return self.bn(self.conv(x))

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, kernel, stride, expand_ratio, act_type='relu'):
        super().__init__()
        assert stride in [1, 2]

        hidden_dim = _make_divisible(inp * expand_ratio, 8)
        self.use_res_connect = stride == 1 and inp == oup

        if expand_ratio == 1:
            layers = [
                ConvBNAct(inp, hidden_dim, kernel, stride, act_type, groups=hidden_dim),
                ConvBNAct(hidden_dim, oup, 1, 1, act_type, groups=oup),
            ]
        else:
            layers = [
                ConvBNAct(inp, hidden_dim, 1, 1, act_type, groups=inp),
                ConvBNAct(hidden_dim, hidden_dim, kernel, stride, act_type, groups=hidden_dim),
                ConvBNAct(hidden_dim, oup, 1, 1, act_type, groups=oup),
            ]

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, 32, 3, 2, act_type='relu'),
            ConvBNAct(32, 32, 3, 1, act_type='relu')
        )

        self.layer1 = nn.Sequential(
            InvertedResidual(32, 32, 3, 1, 1),
            InvertedResidual(32, 32, 3, 1, 1)
        )

        self.layer2 = nn.Sequential(
            InvertedResidual(32, 64, 3, 2, 6),
            InvertedResidual(64, 64, 3, 1, 6)
        )

        self.layer3 = nn.Sequential(
            InvertedResidual(64, 128, 3, 2, 4),
            InvertedResidual(128, 128, 3, 1, 4)
        )

        self.layer4 = nn.Sequential(
            InvertedResidual(128, 256, 3, 2, 2),
            InvertedResidual(256, 256, 3, 1, 2)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()