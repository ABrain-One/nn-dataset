import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, kernel_size=3, dilation=1, groups=1):
        super().__init__()
        hidden_channels = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_channels),
                    nn.ReLU6(inplace=True),
                )
            )

        layers.append(
            nn.Sequential(
                nn.Conv2d(
                    hidden_channels,
                    hidden_channels,
                    kernel_size,
                    stride,
                    padding=dilation * (kernel_size - 1) // 2,
                    dilation=dilation,
                    groups=hidden_channels * groups,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU6(inplace=True),
            )
        )

        if expand_ratio != 1:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(out_channels),
                )
            )

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, kernel_size=3, expand_ratio=3, groups=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, kernel_size=3, expand_ratio=6, groups=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2, expand_ratio=6, groups=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.blocks = nn.Sequential(
            Block(64, 64, kernel_size=3, expand_ratio=4, dilation=2, groups=1),
            Block(64, 64, kernel_size=3, expand_ratio=6, dilation=2, groups=1),
            Block(64, 64, kernel_size=3, expand_ratio=4, dilation=2, groups=1),
            Block(64, 64, kernel_size=3, expand_ratio=6, dilation=2, groups=1),
            Block(64, 64, kernel_size=3, expand_ratio=4, dilation=2, groups=1),
            Block(64, 64, kernel_size=3, expand_ratio=6, dilation=2, groups=1),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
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