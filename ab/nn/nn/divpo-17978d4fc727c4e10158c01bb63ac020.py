import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.dropout = prm.get('dropout', 0.0)
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.weight_decay = prm.get('weight_decay', 0.0)

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            InvertedResidual(64, 96, 3, 1.5, 64, False),
            InvertedResidual(96, 96, 3, 1.5, 64, False),
            InvertedResidual(96, 96, 3, 1.5, 64, False),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(96, 160, kernel_size=1, stride=1),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True)
        )

        self.bottleneck = InvertedResidual(160, 240, 5, 2.0, 48, True)
        self.classifier = nn.Linear(240, self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bottleneck(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

class InvertedResidual(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, expansion_factor, mid_channels, use_se):
        super().__init__()
        assert (kernel_size - 1) % 2 == 0, 'Kernel size should be odd!'
        padding = (kernel_size - 1) // 2

        self.use_res_connect = input_channels == output_channels
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(input_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(mid_channels, mid_channels, kernel_size=kernel_size, stride=1, padding=padding, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU6(inplace=True),
            # se
            SqueezeExcite(mid_channels, reduction=16) if use_se else nn.Sequential(),
            # pw-linear
            nn.Conv2d(mid_channels, output_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(output_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class SqueezeExcite(nn.Module):
    def __init__(self, input_channels, reduction=16):
        super(SqueezeExcite, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(input_channels, input_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(input_channels // reduction, input_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

def supported_hyperparameters():
    return ['lr', 'momentum']