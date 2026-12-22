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
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        layers.append(nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3))
        layers.append(nn.BatchNorm2d(64))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self._last_channels = 64

        layers.append(Block(64, 128, stride=2))
        self._last_channels = 128

        layers.append(Block(128, 128))
        self._last_channels = 128

        layers.append(Block(128, 256, stride=2))
        self._last_channels = 256

        layers.append(Block(256, 256))
        self._last_channels = 256

        layers.append(Block(256, 512, stride=2))
        self._last_channels = 512

        layers.append(Block(512, 512))
        self._last_channels = 512

        layers.append(Block(512, 512))
        self._last_channels = 512

        layers.append(Block(512, 512, stride=2))
        self._last_channels = 512

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
            momentum=self.momentum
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

# Supporting class for the main network, must be defined here:
class Block(nn.Module):
    # Simple depthwise convolution blocks
    # 1x1-conv (1x1, 1, 1) -> 3x3-conv (64, 64, 1, 1) -> 1x1-conv (64, 128, 1, 1)
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, stride, 1, groups=in_c),
            nn.BatchNorm2d(in_c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_c, out_c, 1, 1, 0),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x): return self.conv(x)