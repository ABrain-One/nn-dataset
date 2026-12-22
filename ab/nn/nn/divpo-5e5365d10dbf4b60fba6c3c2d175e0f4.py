import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, self.num_classes)

        if self.in_channels != 3:
            self.transform = nn.Conv2d(3, self.in_channels, kernel_size=1, stride=1, padding=0)
        else:
            self.transform = nn.Identity()

        self._last_dim = 32

    def build_features(self):
        layers = []
        layers.append(nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(32))
        layers.append(nn.ReLU6(inplace=True))

        self._last_dim = 32
        return nn.Sequential(*layers)

    def _depthwise(self, in_channels):
        self._last_dim = in_channels
        return in_channels // 4

    def _pointwise(self, in_channels):
        self._last_dim = in_channels
        return in_channels

    def _round_channels(self, v):
        return max(self._last_dim, round(v))

    def _block_size(self, v):
        return 2 + int(round(v) / 2.4)

    def _kernel_size(self, v):
        return int(min(v * 2.4, 5)) if v < 5 else v

    def _make_round_div(self, n, m):
        return lambda v: max(round(v / m) * m, n)

    def _group_size(self, v):
        return self._make_round_div(16, 16)(v)

    def _depthwise_conv_block(self, in_channels, out_channels, stride, group_size):
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels * self._depthwise(1),
                      self._kernel_size(3), stride, self._kernel_size(1) // 2,
                      groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels * self._depthwise(1)),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * self._depthwise(1),
                      self._pointwise(out_channels),
                      1, 1, 0, bias=False),
            nn.BatchNorm2d(self._pointwise(out_channels)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.transform(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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