import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.expand_conv = nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.expand_bn = nn.BatchNorm2d(in_channels * expansion)
        self.expand_act = nn.ReLU6(inplace=True)

        self.depthwise_conv = nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(in_channels * expansion)

        self.squeeze_conv = nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.squeeze_bn = nn.BatchNorm2d(out_channels)

        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        residual = x

        x = self.expand_conv(x)
        x = self.expand_bn(x)
        x = self.expand_act(x)

        x = self.depthwise_conv(x)
        x = self.depthwise_bn(x)

        x = self.squeeze_conv(x)
        x = self.squeeze_bn(x)

        if self.stride == 1 and self.in_channels == self.out_channels:
            x += residual
        return self.act(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )

        self.blocks = nn.Sequential(
            Block(32, 32),
            Block(32, 32),
            Block(32, 32),
            Block(32, 64, stride=2, expansion=2),
            Block(64, 64),
            Block(64, 64),
            Block(64, 64),
            Block(64, 128, stride=2, expansion=2),
            Block(128, 128),
            Block(128, 128),
            Block(128, 128),
            Block(128, 256, stride=2, expansion=2),
            Block(256, 256),
            Block(256, 256),
            Block(256, 256),
            nn.AdaptiveAvgPool2d(1)
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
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