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
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.bn_stem = nn.BatchNorm2d(64)
        self.act = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = Block(64, 64, kernel_size=3, stride=1, padding=1, num_blocks=3, prm=prm)
        self.layer2 = Block(64, 128, kernel_size=3, stride=2, padding=1, num_blocks=4, prm=prm)
        self.layer3 = Block(128, 256, kernel_size=3, stride=2, padding=1, num_blocks=6, prm=prm)
        self.layer4 = Block(256, 512, kernel_size=3, stride=2, padding=1, num_blocks=3, prm=prm)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.bn_stem(x)
        x = self.act(x)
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, num_blocks, prm):
        super().__init__()
        layers = []
        layers += [
            ResidualUnit(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                prm.get('lr', 0.01),
                prm.get('momentum', 0.9),
            )
        ]
        for _ in range(1, num_blocks):
            layers += [
                ResidualUnit(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=padding,
                    lr=prm.get('lr', 0.01),
                    momentum=prm.get('momentum', 0.9),
                )
            ]
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)

class ResidualUnit(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, lr, momentum):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU()
        self.shortcut = nn.Identity()
        self._init_weights(lr, momentum)
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
    
    def _init_weights(self, lr, momentum):
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if isinstance(param, (nn.Linear, nn.Conv2d)):
                nn.init.kaiming_normal_(param, mode="fan_out", nonlinearity="relu")
                param.data *= lr * (2 / 3) ** 0.5
                nn.init.constant_(self.bn1.weight, 1)
                nn.init.constant_(self.bn1.bias, 0)
                nn.init.constant_(self.bn2.weight, 0)
                nn.init.constant_(self.bn2.bias, 0)
                nn.init.constant_(self.conv2.bias, 0)
                nn.init.zeros_(self.conv2.weight)
                nn.init.constant_(self.conv2.bias, 0)
                nn.init.kaiming_normal_(self.conv2, mode='fan_out', nonlinearity='relu')
                nn.init.zeros_(self.conv2.bias)
                nn.init.constant_(self.bn2.weight, 1)
                nn.init.constant_(self.bn2.bias, 0)
                param.data *= momentum ** 0.5
        
    def forward(self, x):
        b, c, _, _ = x.shape
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.shortcut(identity)
        out = self.act2(out)
        return out