import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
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
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        self.block1 = InvertedResidual(32, 32, 1, 1)
        self.block2 = InvertedResidual(32, 64, 2, 6)
        self.block3 = InvertedResidual(64, 64, 1, 6)
        self.block4 = InvertedResidual(64, 128, 2, 6)
        self.block5 = InvertedResidual(128, 128, 1, 6)
        self.block6 = InvertedResidual(128, 256, 2, 6)
        self.block7 = InvertedResidual(256, 256, 1, 6)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.pool(x)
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


def supported_hyperparameters():
    return {'lr', 'momentum'}


def train(model, train_data, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    model.learn(train_data)
    return model

def get_model(in_shape, out_shape, prm):
    class _Net(Net):
        def train_setup(self, prm):
            self.learning_rate = prm.get('lr', 0.001)
            self.momentum = prm.get('momentum', 0.9)

    _C, _H, _W = in_shape
    _C = 3 if _C == 3 else _C
    _H = _H // 2 if _H % 2 else _H
    _W = _W // 2 if _W % 2 else _W
    in_shape = (_C, _H, _W)
    _size = 1000000
    prm['kernel'] = _k = 32
    while _k * _k * 3 * 32 <= _size:
        _k += 1
    _k = _k - 1
    prm['expand'] = 3
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    _size = 500000
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    _size = 500000
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out'] = 12
    prm['expand'] = 1
    prm['depth'] = 18
    prm['div'] = 4
    prm['out']