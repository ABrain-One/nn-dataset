import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.width_mult = 1.0

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expand_ratio = expand_ratio
        self.use_se = False
        self.block = None

        self._initialize_weights = False
        self.bottleneck = self._make_divisible(
            self.in_channels * self.expand_ratio, round_nearest=8
        )

        if self.in_channels == self.out_channels and self.stride == 1:
            self.conv = nn.Identity()
        elif self.stride > 1:
            self.conv = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    self.bottleneck,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(self.bottleneck),
                nn.ReLU6(inplace=True),
                nn.Conv2d(
                    self.bottleneck,
                    self.out_channels,
                    kernel_size=3,
                    stride=self.stride,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(self.out_channels),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    self.bottleneck,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(self.bottleneck),
                nn.ReLU6(inplace=True),
                nn.Conv2d(
                    self.bottleneck,
                    self.out_channels,
                    kernel_size=3,
                    stride=self.stride,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(self.out_channels),
                nn.ReLU6(inplace=True),
            )

    @staticmethod
    def _make_divisible(v, divisor=8, round_nearest=True):
        if round_nearest:
            v = round(v / divisor) * divisor
        else:
            v = int(v + divisor / 2) // divisor * divisor
        return max(divisor, v)

    def forward(self, x):
        if self.in_channels == self.out_channels and self.stride == 1:
            return self.conv(x)
        if self.stride > 1:
            return self.conv(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # EfficientNet-like inverted residual blocks
        self.block1 = InvertedResidual(3, 32, 2, 3)
        self.block2 = InvertedResidual(32, 32, 1, 3)
        self.block3 = InvertedResidual(32, 64, 2, 3)
        self.block4 = InvertedResidual(64, 64, 1, 3)
        self.block5 = InvertedResidual(64, 128, 2, 3)
        self.block6 = InvertedResidual(128, 128, 1, 3)
        self.block7 = InvertedResidual(128, 256, 2, 3)
        self.block8 = InvertedResidual(256, 256, 1, 3)
        # Classifier
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.pool(x)
        x = self.flatten(x)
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