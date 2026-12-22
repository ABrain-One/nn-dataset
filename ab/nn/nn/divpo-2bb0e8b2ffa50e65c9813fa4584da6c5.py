import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.stem = nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layers = nn.Sequential(
            self._make_layer(64, 64, 1, 3, prm),
            self._make_layer(64, 128, 2, 3, prm),
            self._make_layer(128, 256, 2, 3, prm),
            self._make_layer(256, 512, 2, 3, prm)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
        self.train_setup(prm)

    def _make_layer(self, in_channels, out_channels, strides, repeats, prm):
        layers = []
        layers += [
            BottleneckBlock(in_channels, out_channels, stride=strides, expansion=1, bn_eps=1e-5, bn_momentum=0.1, prm=prm)
        ]
        for _ in range(1, repeats):
            layers += [
                BottleneckBlock(out_channels, out_channels, stride=1, expansion=1, bn_eps=1e-5, bn_momentum=0.1, prm=prm)
            ]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.maxpool(x)
        x = self.layers(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, bn_eps, bn_momentum, prm):
        super().__init__()
        mid_channels = out_channels // expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels, eps=bn_eps, momentum=bn_momentum)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels, eps=bn_eps, momentum=bn_momentum)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = self._shortcut(in_channels, out_channels, stride, expansion)
        self.out_relu = nn.ReLU(inplace=True)

    def _shortcut(self, in_channels, out_channels, stride, expansion):
        if stride == 1 and in_channels == out_channels // expansion:
            return nn.Identity()
        else:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels // expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels // expansion),
                nn.Conv2d(out_channels // expansion, out_channels, kernel_size=1, bias=False)
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out += self.shortcut(identity)
        out = self.out_relu(out)
        return out