import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage1 = nn.Sequential(
            Block(64, 64, stride=1, expansion=1, bn_momentum=prm.get('bn_momentum', 0.9), device=device),
            Block(64, 64, stride=1, expansion=1, bn_momentum=prm.get('bn_momentum', 0.9), device=device)
        )
        self.stage2 = nn.Sequential(
            Block(64, 128, stride=2, expansion=4, bn_momentum=prm.get('bn_momentum', 0.9), device=device),
            Block(128, 128, stride=1, expansion=1, bn_momentum=prm.get('bn_momentum', 0.9), device=device),
            Block(128, 128, stride=1, expansion=1, bn_momentum=prm.get('bn_momentum', 0.9), device=device)
        )
        self.stage3 = nn.Sequential(
            Block(128, 256, stride=2, expansion=4, bn_momentum=prm.get('bn_momentum', 0.9), device=device),
            Block(256, 256, stride=1, expansion=1, bn_momentum=prm.get('bn_momentum', 0.9), device=device),
            Block(256, 256, stride=1, expansion=1, bn_momentum=prm.get('bn_momentum', 0.9), device=device),
            Block(256, 256, stride=1, expansion=1, bn_momentum=prm.get('bn_momentum', 0.9), device=device)
        )
        self.stage4 = nn.Sequential(
            Block(256, 512, stride=2, expansion=4, bn_momentum=prm.get('bn_momentum', 0.9), device=device),
            Block(512, 512, stride=1, expansion=1, bn_momentum=prm.get('bn_momentum', 0.9), device=device)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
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
    def __init__(self, in_channels, out_channels, stride, expansion, bn_momentum, device):
        super().__init__()
        self.expanded_channels = in_channels * expansion
        self.use_shortcut = (stride == 2 or in_channels != out_channels)
        self.expand_conv = nn.Conv2d(in_channels, self.expanded_channels, kernel_size=1, bias=False)
        self.expand_bn = nn.BatchNorm2d(self.expanded_channels, momentum=bn_momentum)
        self.depthwise_conv = nn.Conv2d(self.expanded_channels, self.expanded_channels, kernel_size=3, stride=stride, padding=1, groups=self.expanded_channels, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(self.expanded_channels, momentum=bn_momentum)
        self.contract_conv = nn.Conv2d(self.expanded_channels, out_channels, kernel_size=1, bias=False)
        self.contract_bn = nn.BatchNorm2d(out_channels, momentum=bn_momentum)
        self.activation = nn.ReLU(inplace=True)
        if self.use_shortcut:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            self.shortcut_bn = nn.BatchNorm2d(out_channels, momentum=bn_momentum)

    def forward(self, x):
        identity = x
        x = self.expand_conv(x)
        x = self.expand_bn(x)
        x = self.activation(x)
        x = self.depthwise_conv(x)
        x = self.depthwise_bn(x)
        x = self.activation(x)
        x = self.contract_conv(x)
        x = self.contract_bn(x)
        if self.use_shortcut:
            identity = self.shortcut(identity)
            identity = self.shortcut_bn(identity)
        x += identity
        x = self.activation(x)
        return x