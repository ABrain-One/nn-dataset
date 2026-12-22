import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        hidden_dim = int(out_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=kernel_size, padding=padding, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.relu = nn.ReLU6(inplace=True)
        self.conv2 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.se(x)
        return x

    def fuse_modules(self):
        if all(hasattr(m, "fuse_modules") for m in (self.conv1, self.bn1, self.conv2, self.bn2, self.se)):
            self.conv1, self.conv2, self.se = fuse_conv_bn_act(self.conv1, self.bn1, self.conv2, self.bn2, self.se)
            return True
        return False

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

def fuse_conv_bn_act(conv, bn, conv_next, bn_next, se):
    fuse_conv = conv.clone()
    fuse_conv.weight.data = conv.weight.data * (bn.weight.data / (bn.running_var + bn.eps)**.5)
    fuse_conv.bias.data = conv.bias.data * bn.weight.data / (bn.running_var + bn.eps)**.5 + bn.bias.data
    return fuse_conv, conv_next, se

### Best Hyperparameters (test early_exit_prob=0.3, expansion_ratio=2.1) ###

import torch

class Net(torch.nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = Block(32, 32, expansion=2.1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block3_1 = Block(64, 64, expansion=2.1)
        self.block3_2 = Block(64, 64, expansion=2.1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fuse_ready = all(blk.fuse_modules for blk in (self.block1, self.block2, self.block3_1, self.block3_2))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)
        self.early_exit_prob = prm['early_exit_prob'] if 'early_exit_prob' in prm else 0.3

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3_1(x))
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.early_exit_prob + x; assert 0 <= self.early_exit_prob <= 1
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