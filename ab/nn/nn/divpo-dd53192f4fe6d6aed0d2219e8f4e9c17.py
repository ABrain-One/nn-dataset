import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.expansion = 4
        self.channels = [32, 16, 24, 32, 64, 96, 160, 320, 1280]
        self.input_channels = in_shape[1]
        self.stem = nn.Sequential(
            nn.Conv2d(self.input_channels, self.channels[0], 3, 2, 1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU6(inplace=True),
            InvertedResidual(self.channels[0], self.channels[0], 2, self.expansion),
            InvertedResidual(self.channels[0], self.channels[0], 1, self.expansion),
            InvertedResidual(self.channels[0], self.channels[1], 2, self.expansion),
            InvertedResidual(self.channels[1], self.channels[1], 1, self.expansion),
            InvertedResidual(self.channels[1], self.channels[2], 2, self.expansion),
            InvertedResidual(self.channels[2], self.channels[2], 1, self.expansion),
        )
        self.layer1 = nn.Sequential(
            InvertedResidual(self.channels[2], self.channels[3], 2, self.expansion),
            InvertedResidual(self.channels[3], self.channels[3], 1, self.expansion),
            InvertedResidual(self.channels[3], self.channels[4], 2, self.expansion),
            InvertedResidual(self.channels[4], self.channels[4], 1, self.expansion),
        )
        self.layer2 = nn.Sequential(
            InvertedResidual(self.channels[4], self.channels[5], 2, self.expansion),
            InvertedResidual(self.channels[5], self.channels[5], 1, self.expansion),
        )
        self.layer3 = nn.Sequential(
            InvertedResidual(self.channels[5], self.channels[6], 2, self.expansion),
            InvertedResidual(self.channels[6], self.channels[6], 1, self.expansion),
            InvertedResidual(self.channels[6], self.channels[7], 2, self.expansion),
            InvertedResidual(self.channels[7], self.channels[7], 1, self.expansion),
        )
        self.layer4 = nn.Sequential(
            InvertedResidual(self.channels[7], self.channels[8], 2, self.expansion),
            InvertedResidual(self.channels[8], self.channels[8], 1, self.expansion),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.channels[8], out_shape[0])

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for batch_idx, (data, target) in enumerate(train_data):
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self(data)
            loss = self.criteria(output, target)
            loss.backward()
            self.optimizer.step()