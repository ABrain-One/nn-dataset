import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.width = in_channels * expand_ratio
        self.out_channels = out_channels
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, self.width, 1, 1, 0, bias=False)
            )
            layers.append(nn.BatchNorm2d(self.width))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(self.width, self.width, 3, stride, 1, groups=self.width, bias=False),
            nn.BatchNorm2d(self.width),
            nn.ReLU6(inplace=True),
            nn.Conv2d(self.width, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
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
        in_channels = in_shape[1]  # should be 3 (RGB)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.block1 = InvertedResidual(32, 32, 1, 2)
        self.block2 = InvertedResidual(32, 32, 1, 4)
        self.block3 = InvertedResidual(32, 32, 1, 4)
        self.block4 = InvertedResidual(32, 64, 2, 4)
        self.block5 = InvertedResidual(64, 64, 1, 4)
        self.block6 = InvertedResidual(64, 64, 1, 4)
        self.block7 = InvertedResidual(64, 128, 2, 4)
        self.block8 = InvertedResidual(128, 128, 1, 4)
        self.block9 = InvertedResidual(128, 128, 1, 4)
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=0.2)
        self.linear = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.linear(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.05), momentum=prm.get('momentum', 0.9))

    def learn(self, data_roll):
        self.train()
        for data, target in data_roll:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.forward(data)
            loss = self.criteria(output, target)
            loss.backward()
            self.optimizer.step()