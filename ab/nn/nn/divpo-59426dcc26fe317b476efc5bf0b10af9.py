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

class Residual(nn.Module):
    def __init__(self, in_channels, out_channels, use_conv=False, num_blocks=1):
        super().__init__()
        self.conv_bn = conv_bn if use_conv else nn.Identity()
        self.residual_layers = nn.Sequential(*[
            conv_bn(in_channels, out_channels, stride=1)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        return x + self.residual_layers(self.conv_bn(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])

        self.features = nn.Sequential(
            conv_bn(in_channels, 32, stride=2, leaky=0.1),
            conv_bn(32, 64, stride=2, leaky=0.1),
            conv_bn(64, 128, stride=2, leaky=0.1),
            conv_bn(128, 128, stride=1, leaky=0.1),
            conv_bn(128, 256, stride=2, leaky=0.1),
            conv_bn(256, 256, stride=1, leaky=0.1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None

    def forward(self, x):
        return self.features(x)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )