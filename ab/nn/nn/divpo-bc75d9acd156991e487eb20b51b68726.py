import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)


class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.features = self.build_features()
        self.classifier = nn.Linear(64, self.num_classes)
        self.momentum = prm.get('momentum', 0.9)

        self._create_gated_conv(3)

        self._create_gated_conv(64)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.train_setup(prm)

    def build_features(self):
        layers = []
        layers += [
            Block(self.in_channels, 32),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            Block(32, 64),
        ]
        return nn.Sequential(*layers)

    def _create_gated_conv(self, out_channels):
        class GatedConv(nn.Module):
            def __init__(self, in_channels, out_channels, kernel_size, stride):
                super().__init__()
                self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, bias=False)
                self.bn = nn.BatchNorm2d(out_channels)
                self.sigmoid = nn.Sigmoid()

            def forward(self, x):
                identity = x
                out = self.conv(x)
                out = self.bn(out)
                out = self.sigmoid(out)
                out = out * identity
                return out

        setattr(self, f'gated_conv_{out_channels}', GatedConv(64, out_channels, 3, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

    def supported_hyperparameters():
        return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}