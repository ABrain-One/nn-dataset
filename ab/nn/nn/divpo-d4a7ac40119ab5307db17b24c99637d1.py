import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, inp * expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(inp * expand_ratio, inp * expand_ratio, 3, stride, 1, groups=inp * expand_ratio, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(inp * expand_ratio, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.last_channels = 32

        # MobileNetV2 blocks
        self.inv1 = InvertedResidual(32, 32, 1, 1)
        self.inv2 = InvertedResidual(32, 64, 2, 6)
        self.inv3 = InvertedResidual(64, 64, 1, 6)
        self.inv4 = InvertedResidual(64, 96, 2, 6)
        self.inv5 = InvertedResidual(96, 96, 1, 6)
        self.inv6 = InvertedResidual(96, 128, 2, 6)
        self.inv7 = InvertedResidual(128, 160, 1, 6)
        self.inv8 = InvertedResidual(160, 320, 2, 6)
        self.inv9 = InvertedResidual(320, 320, 1, 6)
        self.inv10 = InvertedResidual(320, 320, 1, 6)
        self.inv11 = InvertedResidual(320, 320, 1, 6)
        self.inv12 = InvertedResidual(320, 320, 1, 6)
        self.inv13 = InvertedResidual(320, 320, 1, 6)
        self.inv14 = InvertedResidual(320, 320, 1, 6)
        self.inv15 = InvertedResidual(320, 320, 1, 6)
        self.inv16 = InvertedResidual(320, 320, 1, 6)
        self.inv17 = InvertedResidual(320, 320, 1, 6)
        self.inv18 = InvertedResidual(320, 320, 1, 6)
        self.inv19 = InvertedResidual(320, 320, 1, 6)
        self.inv20 = InvertedResidual(320, 320, 1, 6)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(320, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.dropout = prm.get('dropout', 0)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.inv1(x)
        x = self.inv2(x)
        x = self.inv3(x)
        x = self.inv4(x)
        x = self.inv5(x)
        x = self.inv6(x)
        x = self.inv7(x)
        x = self.inv8(x)
        x = self.inv9(x)
        x = self.inv10(x)
        x = self.inv11(x)
        x = self.inv12(x)
        x = self.inv13(x)
        x = self.inv14(x)
        x = self.inv15(x)
        x = self.inv16(x)
        x = self.inv17(x)
        x = self.inv18(x)
        x = self.inv19(x)
        x = self.inv20(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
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