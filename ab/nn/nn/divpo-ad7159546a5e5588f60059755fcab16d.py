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
            self.residual = True
            self.conv4 = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            self.bn4 = nn.BatchNorm2d(out_channels)
        else:
            self.residual = False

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

        if self.residual:
            out += self.conv4(x)
            out = self.bn4(out)
        out = self.relu(out)
        return out

class SEModule(nn.Module):
    def __init__(self, channels, reduction):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, padding=0, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, padding=0, bias=False)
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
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
        self.layer1 = Block(64, 128, stride=2)
        self.layer2 = self._make_layer(128, 128, 3, 1.0, 2)
        self.layer3 = self._make_layer(128, 256, 3, 6.0, 2)
        self.layer4 = self._make_layer(256, 256, 3, 6.0, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = self._build_optimizer(prm)

    def _make_layer(self, in_channels, out_channels, blocks, expansion, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion))
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels, expansion=expansion))
        return nn.Sequential(*layers)

    def _build_optimizer(self, prm):
        params = list(self.parameters())
        learning_rate = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        optimizer = torch.optim.SGD(params, learning_rate, momentum=momentum, weight_decay=0.0001)
        return optimizer

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = self.optimizer or self._build_optimizer(prm)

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

 # Parameters: 500000.000000
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity
## Equity