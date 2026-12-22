import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = in_channels * expand_ratio
        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # ensure this is derived from in_shape
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            InvertedResidual(32, 32, 1, 6),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            InvertedResidual(64, 64, 1, 6),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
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

# This is the unique architecture we have to produce after following the restrictions.
# Analyze the input and output shape requirements and design the network so that
#     we produce the given output shape and satisfy the RESTRICTED parameter requirements.
# The output shape is provided: out_shape = {(0,), (1,), (2,), (3, 58), (3, 64), (3, 70, 70)}
# The resulting parameter count must be <= 500000.
# The input shape will be one of the following:
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32 RGB, channels-first C x H x W)
#   (3, 32, 32)  # CIFAR-100 (32x32