import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(round(inp * expand_ratio))
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class MobileNetV3_Large(nn.Module):
    def __init__(self, num_classes=10):
        super(MobileNetV3_Large, self).__init__()
        self.features = nn.Sequential(
            # First layer: 32x32x3 -> 16x16x32
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            # Inverted residual blocks
            InvertedResidual(32, 16, 1, 0.5),
            InvertedResidual(16, 24, 2, 0.5),
            InvertedResidual(24, 24, 1, 0.5),
            InvertedResidual(24, 32, 2, 1.5),
            InvertedResidual(32, 32, 1, 0.5),
            InvertedResidual(32, 64, 2, 1.5),
            InvertedResidual(64, 64, 1, 0.5),
            InvertedResidual(64, 96, 1, 1.5),
            InvertedResidual(96, 96, 1, 0.5),
            InvertedResidual(96, 160, 2, 1.5),
            InvertedResidual(160, 160, 1, 0.5),
            InvertedResidual(160, 320, 1, 1.5),
            # Final layer: 16x16x320 -> 16x16x1280
            nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.mobilenet = MobileNetV3_Large(num_classes=out_shape[0])
        self.mobilenet.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.weight_decay = prm.get('weight_decay', 0.0005)

    def forward(self, x):
        return self.mobilenet(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=self.weight_decay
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