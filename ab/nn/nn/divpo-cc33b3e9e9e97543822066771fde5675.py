import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size=3, padding=1):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        expand_channels = in_channels * expand_ratio
        layers.append(nn.Conv2d(in_channels, expand_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(expand_channels))
        layers.append(nn.ReLU6(inplace=True))

        layers.append(nn.Conv2d(expand_channels, expand_channels, kernel_size=kernel_size, padding=padding, stride=stride, groups=expand_channels, bias=False))
        layers.append(nn.BatchNorm2d(expand_channels))
        layers.append(nn.ReLU6(inplace=True))

        layers.append(nn.Conv2d(expand_channels, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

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
        dropout = prm.get('dropout', 0.2)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, stride=1, expand_ratio=1),
            InvertedResidual(32, 32, stride=2, expand_ratio=4),
            InvertedResidual(32, 64, stride=2, expand_ratio=4)
        )

        self.layer1 = nn.Sequential(
            InvertedResidual(64, 64, stride=1, expand_ratio=1),
            InvertedResidual(64, 64, stride=1, expand_ratio=2)
        )

        self.layer2 = nn.Sequential(
            InvertedResidual(64, 96, stride=2, expand_ratio=4),
            InvertedResidual(96, 96, stride=1, expand_ratio=4),
            InvertedResidual(96, 160, stride=2, expand_ratio=4)
        )

        self.layer3 = nn.Sequential(
            InvertedResidual(160, 320, stride=2, expand_ratio=4),
            InvertedResidual(320, 320, stride=1, expand_ratio=4)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, num_classes)

        self._initialize_weights()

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

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)