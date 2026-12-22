import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.eps = 1e-6

        hidden_dim = round(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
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

    def profile(self, x):
        return self.conv(x).mean((2, 3)).sum()


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.channels = [32, 64, 96, 192, 384, 768]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, self.channels[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(
            InvertedResidual(self.channels[0], self.channels[0], 1, 1),
            InvertedResidual(self.channels[0], self.channels[0], 1, 1),
            InvertedResidual(self.channels[0], self.channels[0], 1, 1),
        )
        self.layer2 = nn.Sequential(
            InvertedResidual(self.channels[0], self.channels[1], 2, 6),
            InvertedResidual(self.channels[1], self.channels[1], 1, 6),
            InvertedResidual(self.channels[1], self.channels[1], 1, 6),
        )
        self.layer3 = nn.Sequential(
            InvertedResidual(self.channels[1], self.channels[2], 2, 6),
            InvertedResidual(self.channels[2], self.channels[2], 1, 6),
            InvertedResidual(self.channels[2], self.channels[2], 1, 6),
        )
        self.layer4 = nn.Sequential(
            InvertedResidual(self.channels[2], self.channels[3], 2, 6),
            InvertedResidual(self.channels[3], self.channels[3], 1, 6),
            InvertedResidual(self.channels[3], self.channels[3], 1, 6),
        )
        self.layer5 = nn.Sequential(
            InvertedResidual(self.channels[3], self.channels[4], 2, 6),
            InvertedResidual(self.channels[4], self.channels[4], 1, 6),
            InvertedResidual(self.channels[4], self.channels[4], 1, 6),
        )
        self.layer6 = nn.Sequential(
            InvertedResidual(self.channels[4], self.channels[5], 2, 6),
            InvertedResidual(self.channels[5], self.channels[5], 1, 6),
            InvertedResidual(self.channels[5], self.channels[5], 1, 6),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.channels[5], num_classes)

        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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