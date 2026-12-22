import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_bn(in_channels, out_channels, stride = 1, groups = 1, dilation = 1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            3,
            stride,
            1,
            dilation,
            groups,
            bias = False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU6(inplace = True)
    )

class Block(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride = 1, groups = 1, base_width = 64, dilation = 1, norm_layer = None):
        super(Block, self).__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(out_channels * (base_width / 64.)) * groups

        self.conv1 = conv_bn(in_channels, width, stride)
        self.conv2 = conv_bn(width, out_channels, groups = groups, dilation = dilation)

        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias = False),
                norm_layer(out_channels),
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out += self.skip(x)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = Block(32, 32, stride=1)
        self.layer2 = Block(32, 64, stride=2, groups=2)
        self.layer3 = Block(64, 96, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(96, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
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