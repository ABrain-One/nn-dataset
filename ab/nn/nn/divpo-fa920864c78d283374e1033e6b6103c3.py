import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, se_ratio=0.25, nl_layer=nn.ReLU6, drop=0.0):
        super().__init__()
        self.expand_ratio = expand_ratio
        self.se_ratio = se_ratio
        self.use_se = se_ratio > 0.0
        self.dropout = drop

        out_channels = out_channels
        inp = int(in_channels * expand_ratio)
        stride = stride

        if self.expand_ratio != 1:
            self.expand_conv = nn.Conv2d(in_channels, inp, 1, bias=False)
        self.conv1 = nn.Conv2d(inp, inp, 3, padding=1, stride=stride, groups=inp, bias=False)
        self.conv1_bn = nn.BatchNorm2d(inp)

        if self.use_se:
            num_se_channels = max(1, int(inp * se_ratio))
            self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                    nn.Conv2d(inp, num_se_channels, 1, bias=True),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(num_se_channels, inp, 1, bias=True),
                                    nn.Sigmoid())

        self.conv2 = nn.Conv2d(inp, out_channels, 1, bias=False)
        self.conv2_bn = nn.BatchNorm2d(out_channels)
        self.nl = nl_layer(inplace=True)

        if self.dropout > 0.0:
            self.drop = nn.Dropout2d(self.dropout)

    def forward(self, x):
        if self.expand_ratio != 1:
            x = self.expand_conv(x)

        x = self.conv1_bn(self.nl(self.conv1(x)))

        if self.use_se:
            x = x * self.se(x)

        x = self.conv2_bn(self.nl(self.conv2(x)))

        if self.dropout > 0.0:
            x = self.drop(x)

        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, expand_ratio=3, se_ratio=0.0),
            Block(32, 32, expand_ratio=3, se_ratio=0.0),
            nn.MaxPool2d(2, 2),
            Block(32, 64, expand_ratio=4, se_ratio=0.0, drop=prm.get('dropout', 0.0)),
            Block(64, 64, expand_ratio=4, se_ratio=0.0, drop=prm.get('dropout', 0.0)),
            nn.MaxPool2d(2, 2),
            Block(64, 128, expand_ratio=4, se_ratio=0.0, drop=prm.get('dropout', 0.0)),
            Block(128, 128, expand_ratio=4, se_ratio=0.0, drop=prm.get('dropout', 0.0)),
            nn.MaxPool2d(2, 2)
        )

        self.blocks = nn.Sequential(
            Block(128, 128, expand_ratio=4, se_ratio=0.0, drop=prm.get('dropout', 0.0)),
            Block(128, 128, expand_ratio=4, se_ratio=0.0, drop=prm.get('dropout', 0.0)),
            Block(128, 128, expand_ratio=4, se_ratio=0.0, drop=prm.get('dropout', 0.0)),
            Block(128, 128, expand_ratio=4, se_ratio=0.0, drop=prm.get('dropout', 0.0))
        )

        self.classifier = nn.Linear(128, num_classes)

        self.momentum = None
        self.device = device

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=[2, 3])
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
        self.momentum = nn.BatchNorm2d(128, momentum=0.9).to(self.device)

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