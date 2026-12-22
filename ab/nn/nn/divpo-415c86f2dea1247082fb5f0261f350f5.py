import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_channels = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            # pw
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_channels),
                    nn.ReLU6(inplace=True),
                )
            )
        layers.extend([
            # dw
            nn.Sequential(
                nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1,
                          groups=hidden_channels, bias=False),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU6(inplace=True),
            ),
            # pw-linear
            nn.Sequential(
                nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class MobileNetV3_Large(nn.Module):
    def __init__(self, num_classes):
        super(MobileNetV3_Large, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            # block 1
            InvertedResidual(16, 16, 1, 2.5),
            InvertedResidual(16, 24, 2, 2.3),
            InvertedResidual(24, 24, 1, 4.5),
            InvertedResidual(24, 48, 2, 3.6),
            InvertedResidual(48, 48, 1, 6.1),
            # block 2
            InvertedResidual(48, 96, 2, 5.0),
            InvertedResidual(96, 96, 1, 3.4),
            InvertedResidual(96, 96, 1, 3.4),
            InvertedResidual(96, 96, 1, 3.4),
            InvertedResidual(96, 96, 1, 3.4),
            InvertedResidual(96, 96, 1, 3.4),
            InvertedResidual(96, 192, 2, 6.2),
            InvertedResidual(192, 192, 1, 6.2),
            InvertedResidual(192, 192, 1, 6.2),
            InvertedResidual(192, 192, 1, 6.2),
            InvertedResidual(192, 192, 1, 6.2),
            InvertedResidual(192, 192, 1, 6.2),
            InvertedResidual(192, 192, 1, 6.2),
            InvertedResidual(192, 192, 1, 6.2),
            InvertedResidual(192, 192, 1, 6.2),
            # block 3
            InvertedResidual(192, 320, 2, 4.0),
            InvertedResidual(320, 320, 1, 4.0),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.model = MobileNetV3_Large(num_classes=num_classes)

        # Learning rate and momentum should be provided in prm
        self.learning_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()