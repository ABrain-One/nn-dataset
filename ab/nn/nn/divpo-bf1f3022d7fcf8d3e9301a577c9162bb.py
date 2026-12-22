import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.stem_relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = nn.Sequential(
            Block(64, 64, stride=1, use_bias=False, bn_idx=1, prm=prm),
            Block(64, 64, stride=1, use_bias=True, bn_idx=2, prm=prm)
        )
        self.layer2 = nn.Sequential(
            Block(64, 128, stride=2, use_bias=False, bn_idx=3, prm=prm),
            Block(128, 128, stride=1, use_bias=True, bn_idx=4, prm=prm),
            Block(128, 128, stride=1, use_bias=True, bn_idx=5, prm=prm)
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=2, use_bias=False, bn_idx=6, prm=prm),
            Block(256, 256, stride=1, use_bias=True, bn_idx=7, prm=prm),
            Block(256, 256, stride=1, use_bias=True, bn_idx=8, prm=prm),
            Block(256, 256, stride=1, use_bias=True, bn_idx=9, prm=prm)
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, stride=1, use_bias=False, bn_idx=10, prm=prm),
            Block(512, 512, stride=1, use_bias=True, bn_idx=11, prm=prm)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, use_bias, bn_idx, prm):
        super().__init__()
        self.use_bias = use_bias
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=use_bias)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=not use_bias)
        if not use_bias:
            self.bn3 = nn.BatchNorm2d(out_channels)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.prm = prm
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        identity = x
        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        if not self.use_bias:
            out = self.bn3(out)
        out += self.shortcut(identity)
        out = self.relu(out)
        return out