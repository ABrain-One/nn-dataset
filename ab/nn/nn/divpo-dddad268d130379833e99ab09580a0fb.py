import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        hidden_channels = int(in_channels * expansion)
        self.use_resnet_block = expansion != 1

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        if self.use_resnet_block:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Sequential()

    def forward(self, x):
        out = self.conv(x)
        out += self.residual(x) if self.use_resnet_block else x
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, expansion=1),
            Block(32, 32, expansion=1)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1, 2)
        self.layer2 = self._make_layer(32, 64, 3, 2, 2, expansion=6)
        self.layer3 = self._make_layer(64, 128, 3, 2, 2, expansion=6)
        self.layer4 = self._make_layer(128, 256, 3, 2, 2, expansion=6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.momentum = prm.get('momentum', 0.9)
        self.lr = prm.get('lr', 0.01)

    def _make_layer(self, in_channels, out_channels, kernel_size, stride, num_blocks, expansion=6):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        layers.append(Block(in_channels, out_channels, strides[0], expansion))
        for i in range(1, num_blocks):
            layers.append(Block(out_channels, out_channels, strides[i], expansion))
        return nn.Sequential(*layers)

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
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_depth(self):
        return self._get_depth(self.stem) + 5

    def _get_depth(self, container):
        total = 1
        for obj in container:
            if isinstance(obj, nn.Sequential):
                total += self._get_depth(obj)
        return total

    def get_width(self):
        return self._get_width(self.stem)

    def _get_width(self, container):
        layers = []
        for obj in container:
            if isinstance(obj, Block):
                layers.append(obj.out_channels)
        return max(layers) if layers else 0