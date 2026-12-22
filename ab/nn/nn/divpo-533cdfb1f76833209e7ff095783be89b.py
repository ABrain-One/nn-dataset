import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        self._in_channels = inp
        self._out_channels = oup
        self._expand_ratio = expand_ratio

        hidden_dim = int(round(inp * expand_ratio))
        self._depthwise_conv = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            3,
            stride=stride,
            padding=1,
            groups=hidden_dim,
        )
        self._bn1 = nn.BatchNorm2d(hidden_dim)
        self._conv1 = nn.Conv2d(hidden_dim, oup, 1, 1, 0)
        self._bn2 = nn.BatchNorm2d(oup)

    def forward(self, x):
        if not self.use_res_connect:
            return self.conv(x)
        return x

    @property
    def conv(self):
        # Builds the expanded residual.
        layers = [
            # pointwise
            nn.Conv2d(self._in_channels, self._expanded_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self._expanded_channels),
            nn.ReLU6(inplace=True),
            # depthwise
            self._depthwise_conv,
            self._bn1,
            nn.ReLU6(inplace=True),
            # pointwise
            self._conv1,
            self._bn2,
        ]
        return nn.Sequential(*layers)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 1),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 64, 1, 1),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Linear(64 * 6 * 6, out_shape[0])

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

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
            self.optimizer.step()