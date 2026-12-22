import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                ConvBnAct(in_channels, in_channels * expand_ratio, 1, 1, 0, nn.ReLU6(inplace=True))
            )
        layers.extend([
            ConvBnAct(in_channels * expand_ratio, in_channels, 3, stride, 1, nn.ReLU6(inplace=True)),
            ConvBn(in_channels, out_channels, 1, 1, 0),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class ConvBnAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, act_layer):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.01)
        self.act = act_layer

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class ConvBn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.01)

    def forward(self, x):
        return self.bn(self.conv(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            ConvBnAct(in_channels, 32, 3, 2, 1, nn.ReLU6(inplace=True)),
            ConvBnAct(32, 32, 3, 1, 1, nn.ReLU6(inplace=True)),
            ConvBnAct(32, 64, 3, 2, 1, nn.ReLU6(inplace=True)),
            ConvBnAct(64, 64, 3, 1, 1, nn.ReLU6(inplace=True)),
            ConvBnAct(64, 128, 3, 2, 1, nn.ReLU6(inplace=True)),
            ConvBnAct(128, 128, 3, 1, 1, nn.ReLU6(inplace=True)),
            nn.MaxPool2d(2, 2),
            InvertedResidual(128, 256, 2, 6),
            InvertedResidual(256, 256, 1, 6),
            ConvBnAct(256, 256, 3, 1, 1, nn.ReLU6(inplace=True)),
        )
        self.classifier = nn.Linear(256, num_classes)
        self._build_from_cfg(prm)

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        return self.classifier(x)

    def _build_from_cfg(self, prm):
        lr = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=momentum, weight_decay=0.0001)

    def train_setup(self, prm):
        self.to(self.device)
        self._build_from_cfg(prm)

    def learn(self, train_data):
        self.train()
        for x, y in train_data:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            loss = nn.CrossEntropyLoss()(self(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(in_shape={self.in_shape}, out_shape={self.out_shape}, prm={self.prm}, device={self.device})'