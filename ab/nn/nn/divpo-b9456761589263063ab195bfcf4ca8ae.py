import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(in_channels * expand_ratio))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(
                in_channels * expand_ratio,
                in_channels * expand_ratio,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels * expand_ratio,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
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
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.drop_rate = prm.get('dropout', 0.0)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        layers += [
            InvertedResidual(
                in_channels=self.in_channels,
                out_channels=32,
                expand_ratio=1,
                stride=2,
            ),
            InvertedResidual(
                in_channels=32,
                out_channels=64,
                expand_ratio=6,
                stride=2,
            ),
            InvertedResidual(
                in_channels=64,
                out_channels=128,
                expand_ratio=4,
                stride=2,
            ),
            InvertedResidual(
                in_channels=128,
                out_channels=256,
                expand_ratio=3,
                stride=2,
            ),
        ]
        self._last_channels = 256
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters_dist():
        return {'lr', 'momentum'}

    def get_drop_out(self):
        return self.drop_rate

    def get_momentum(self):
        return self.momentum

    def get_input_channels(self):
        return self.in_channels

    def get_width(self):
        return self._last_channels

    def get_height(self):
        return self.image_size

    def get_num_classes(self):
        return self.num_classes

    def get_total_params(self):
        return sum(p.numel() for p in self.parameters())

    def get_hyperparameters(self):
        return self.supported_hyperparameters()

    def get_hyperparameters_dist(self):
        return self.supported_hyperparameters_dist()

    def get_device(self):
        return self.device

    def to_device(self, device):
        self.device = device
        return self.to(device)