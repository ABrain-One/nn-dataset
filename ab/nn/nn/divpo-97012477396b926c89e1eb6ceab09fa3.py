import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4):
        super().__init__()
        hidden_channels = int(in_channels * expand_ratio)
        self.use_res = stride == 1 and in_channels == out_channels

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res:
            return x + self.block(x)
        else:
            return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expand_ratio=3),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 2),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 2)
        )
        self.blocks = nn.Sequential(
            Block(128, 128),
            Block(128, 128),
            Block(128, 256, 2),
            Block(256, 256),
            Block(256, 256),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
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

class _InvertedResidual(nn.Module):
    def __init__(self, input_channel, expand_ratio, stride, out_channel, se_ratio=0.25):
        super(_InvertedResidual, self).__init__()
        hidden_channel = int(input_channel * expand_ratio)
        self.use_res = stride == 1 and input_channel == out_channel

        layers = []
        if expand_ratio != 1:
            layers.append(
                InvertedResidual(input_channel, hidden_channel, stride, input_channel, se_ratio=se_ratio))
        layers.extend([
            nn.Conv2d(hidden_channel, hidden_channel, 3, 1, 1, groups=hidden_channel, bias=False),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channel, out_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channel)
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res:
            return x + self.conv(x)
        else:
            return self.conv(x)

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, act_func='relu6'):
        super(InvertedResidual, self).__init__()
        if act_func not in ['relu', 'relu6']:
            raise NotImplementedError()

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res = stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(inp, hidden_dim, kernel_size=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True) if act_func == 'relu6' else nn.ReLU(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim,
                      bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True) if act_func == 'relu6' else nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, oup, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        ])

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res:
            return x + self.block(x)
        else:
            return self.block(x)