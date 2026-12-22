import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEModule(out_channels, 16)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        if in_channels == out_channels and stride == 1:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x)
        out = self.se(out)
        return out

class SEModule(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 64, stride=2),
            Block(64, 64, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(64, 128, 3, stride=1)
        self.layer2 = self._make_layer(128, 256, 3, stride=2)
        self.layer3 = self._make_layer(256, 512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels, expansion=6))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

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

    def get_complexity(self):
        return get_flops(self, input_size=(32, 3, 32, 32))

def get_flops(model, input_size):
    flops = FlopsCount(model)
    input = torch.randn(*input_size)
    flops(input)
    return flops.count

class FlopsCount(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.count = 0

    def forward(self, x):
        self.module.eval()
        with torch.no_grad():
            self.module(x)
        return x

    def __call__(self, x):
        self.count = 0
        self.forward(x)
        return self.count

    def reset(self):
        self.count = 0

    def count_conv2d(self, module):
        if not isinstance(module, nn.Conv2d):
            return
        _, _, kH, kW = module.weight.size()
        batch, channels, height, width = module.input_size
        # Conv2d flops: (kh * kw * Cin * Cout + 1) * batch * H * W
        self.count += (kH * kW * module.in_channels * module.out_channels + 1) * batch * height * width

    def count_linear(self, module):
        if not isinstance(module, nn.Linear):
            return
        # Linear flops: 2 * (m * n + m + n)
        self.count += 2 * (module.in_features * module.out_features + module.in_features + module.out_features)

    def count_bn(self, module):
        if not isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            return
        # BatchNorm flops: 2 * C * H * W
        self.count += 2 * module.num_features * module.input_size[2] * module.input_size[3]

    def count_act(self, module):
        if isinstance(module, (nn.ReLU, nn.LeakyReLU, nn.ReLU6, nn.PReLU)):
            self.count += module.input_size[1] * module.input