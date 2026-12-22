import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ConvBnRelu(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super(ConvBnRelu, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, use_se):
        super(InvertedResidual, self).__init__()
        self.use_se = use_se
        hidden_channels = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            ConvBnRelu(in_channels, hidden_channels, kernel_size=1),
            ConvBnRelu(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1),
            ConvBnRelu(hidden_channels, out_channels, kernel_size=1)
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 16, out_channels, 1),
            nn.Sigmoid(),
        ) if self.use_se else None

    def forward(self, x):
        x = self.conv(x)
        if self.use_se:
            x = x * self.se(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = ConvBnRelu(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(InvertedResidual, 32, 32, 3, 1, use_se=True)
        self.layer2 = self._make_layer(InvertedResidual, 32, 64, 3, 2, use_se=True)
        self.layer3 = self._make_layer(InvertedResidual, 64, 128, 3, 2, use_se=True)
        self.layer4 = self._make_layer(InvertedResidual, 128, 256, 3, 2, use_se=True)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(256 * 6 * 6, num_classes)

    def _make_layer(self, block, in_channels, out_channels, blocks, stride, use_se):
        layers = []
        layers.append(block(in_channels, out_channels, stride, expand_ratio=1, use_se=use_se))
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(in_channels, out_channels, stride=1, expand_ratio=1, use_se=use_se))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()