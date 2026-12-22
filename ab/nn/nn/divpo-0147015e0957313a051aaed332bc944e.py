import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        C = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=C,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    groups=1,
                    bias=False,
                )
            )
            layers.append(nn.BatchNorm2d(C))
            layers.append(nn.ReLU6(inplace=True))
        layers.append(
            nn.Conv2d(
                in_channels=C,
                out_channels=C,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=C,
                bias=False,
            )
        )
        layers.append(nn.BatchNorm2d(C))
        layers.append(nn.ReLU6(inplace=True))
        layers.append(
            nn.Conv2d(
                in_channels=C,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                groups=1,
                bias=False,
            )
        )
        layers.append(nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        inverted_residual_config = [
            [3, 1, 16, 1],
            [3, 1, 24, 3],
            [3, 1, 40, 3],
        ]
        input_channel = 32
        last_channel = 40
        self.bneck = nn.ModuleList()
        for v, i, e, n in inverted_residual_config:
            block = InvertedResidual(input_channel, e, v, n)
            self.bneck.append(block)
            input_channel = e
        self.bneck.append(
            nn.Conv2d(input_channel, last_channel, kernel_size=1, stride=1, padding=0, groups=last_channel, bias=False)
        )

        self.conv_last = nn.Sequential(
            nn.Conv2d(last_channel, 32, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.stem(x)
        for bneck in self.bneck:
            x = bneck(x)
        x = self.conv_last(x)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.025),
            momentum=prm.get('momentum', 0.9),
        )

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