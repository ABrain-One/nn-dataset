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

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, leaky=0):
        super(ResBlock, self).__init__()
        self.conv1 = conv_bn(in_channels, out_channels, stride, leaky)
        self.conv2 = conv_bn(out_channels, out_channels, leaky=leaky)
        self.conv3 = conv_bn(out_channels, out_channels, leaky=leaky)
        self.conv4 = conv_bn(out_channels, out_channels, leaky=leaky)
        self.conv5 = conv_bn(out_channels, out_channels, leaky=leaky)
        self.conv6 = conv_bn(out_channels, out_channels, leaky=leaky)
        self.conv7 = conv_bn(out_channels, out_channels, leaky=leaky)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.conv7(x)
        x = x + self.shortcut(residual)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            ResBlock(16, 32, 1, leaky=0.1),
            nn.MaxPool2d(2, 2),
            ResBlock(32, 64, 1, leaky=0.1),
            nn.MaxPool2d(2, 2),
            ResBlock(64, 128, 1, leaky=0.1),
            nn.MaxPool2d(2, 2),
        )

        self.features = nn.Sequential(
            ResBlock(128, 256, 1, leaky=0.1),
            nn.MaxPool2d(2, 2),
            nn.Dropout(p=0.5),
        )

        self.classifier = nn.Linear(256, out_shape[0])
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()