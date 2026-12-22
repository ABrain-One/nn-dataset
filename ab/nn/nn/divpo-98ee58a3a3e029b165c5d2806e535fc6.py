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

        self.res_connection = (in_channels == out_channels) and (stride == 1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = self.se(out)

        if self.res_connection:
            out = out + x
        return self.relu(out)

class SEModule(nn.Module):
    def __init__(self, channels, reduction):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.avg_pool(x)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return x * out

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
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, expansion=6)
        self.layer2 = self._make_layer(32, 32, 3, 1, 6, False)
        self.layer3 = self._make_layer(32, 64, 2, 1, 6, True)
        self.layer4 = self._make_layer(64, 64, 3, 1, 6, False)
        self.layer5 = self._make_layer(64, 128, 2, 1, 6, True)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

        self.momentum = prm.get('momentum', 0.9)
        self.lr = prm.get('lr', 0.01)
        self.dropout = prm.get('dropout', 0.3)

    def _make_layer(self, in_channels, out_channels, blocks, stride, expansion, start):
        layers = []
        if start:
            layers.append(Block(in_channels, out_channels, stride=stride, expansion=expansion))
            in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels, expansion=expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.0)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def get_complexity(self):
        return get_flops(self, tuple(in_shape[1:] for in_shape in self.input_resolution))

def get_flops(model, input_resolution):
    flops = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if isinstance(module, nn.Linear):
                kernel_H, kernel_W = 1, 1
                stride = 1
            else:
                kernel_H, kernel_W = module.kernel_size
                stride = module.stride
            pad_H, pad_W = module.padding
            out_H, out_W = (input_resolution[0] + pad_H - kernel_H) / stride + 1, (input_resolution[1] + pad_W - kernel_W) / stride + 1
            flops += module.in_channels * module.out_channels * kernel_H * kernel_W * input_resolution[0] * input_resolution[1]
            flops += module.out_channels * out_H * out_W
        elif isinstance(module, nn.BatchNorm2d):
            flops += module.running_mean.numel() * 2
    return flops