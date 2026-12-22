import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def _norm(channels, mode, momentum=0.9):
    if mode == 'batchnorm':
        return nn.BatchNorm2d(channels, momentum=momentum)
    elif mode == 'instancenorm':
        return nn.InstanceNorm2d(channels)
    else:
        raise ValueError("mode must be 'batchnorm' or 'instancenorm'")

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, norm_mode, momentum=0.9):
        super().__init__()
        hidden_channels = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
                _norm(hidden_channels, norm_mode, momentum),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            _norm(hidden_channels, norm_mode, momentum),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            _norm(out_channels, norm_mode, momentum),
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
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32, momentum=0.9),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32, momentum=0.9),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, momentum=0.9),
            nn.ReLU6(inplace=True),
            InvertedResidual(64, 64, 1, 3, 'batchnorm', momentum=0.9),
            InvertedResidual(64, 64, 1, 3, 'batchnorm', momentum=0.9),
            InvertedResidual(64, 64, 1, 3, 'batchnorm', momentum=0.9),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128, momentum=0.9),
            nn.ReLU6(inplace=True),
            InvertedResidual(128, 128, 1, 3, 'batchnorm', momentum=0.9),
            InvertedResidual(128, 128, 1, 3, 'batchnorm', momentum=0.9),
            InvertedResidual(128, 128, 1, 3, 'batchnorm', momentum=0.9),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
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