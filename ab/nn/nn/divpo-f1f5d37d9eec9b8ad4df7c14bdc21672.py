import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_bn(inp, oup, stride = 1, leaky = 0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )

def conv_dw(inp, oup, stride = 1, leaky = 0):
    return nn.Sequential(
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),

        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )

class MobileNetV1(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(MobileNetV1, self).__init__()
        self.features = nn.Sequential(
            conv_bn(in_channels, 32, stride=2, leaky=0.1),
            conv_dw(32, 32, stride=1, leaky=0.1),
            conv_dw(32, 64, stride=2, leaky=0.1),
            conv_dw(64, 64, stride=1, leaky=0.1),
            conv_dw(64, 128, stride=2, leaky=0.1),
            conv_dw(128, 128, stride=1, leaky=0.1),
            conv_dw(128, 256, stride=2, leaky=0.1),
            conv_dw(256, 256, stride=1, leaky=0.1),
            conv_dw(256, 512, stride=2, leaky=0.1),
            conv_dw(512, 512, stride=1, leaky=0.1),
            conv_dw(512, 512, stride=1, leaky=0.1),
            conv_dw(512, 512, stride=1, leaky=0.1),
            conv_dw(512, 512, stride=1, leaky=0.1),
            conv_dw(512, 512, stride=1, leaky=0.1),
            conv_dw(512, 1024, stride=2, leaky=0.1),
            conv_dw(1024, 1024, stride=1, leaky=0.1),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(-1, 1024)
        x = self.classifier(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes

        self.backbone = MobileNetV1(in_channels, num_classes)
        self.classifier = nn.Linear(num_classes, num_classes)

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.backbone(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(learning_rate={self.learning_rate}, momentum={self.momentum})"
        )

def supported_hyperparameters():
    return {'lr', 'momentum'}