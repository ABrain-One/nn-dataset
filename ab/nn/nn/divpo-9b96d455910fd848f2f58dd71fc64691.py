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

class MobileNetV3_Small(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(MobileNetV3_Small, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.features = nn.Sequential(
            # stem 3x3 conv
            nn.Conv2d(self.in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
            
            # inverted residual blocks
            InvertedResidual(16, 16, 2, 3),
            InvertedResidual(16, 24, 2, 3),
            InvertedResidual(24, 24, 1, 3),
            InvertedResidual(24, 32, 2, 3),
            InvertedResidual(32, 32, 1, 3),
            InvertedResidual(32, 64, 2, 3),
            
            # final pointwise
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, self.num_classes)

    def forward(self, x):
        x = self.features(x)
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

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(MobileNetV3_Small):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(in_shape, out_shape, prm, device)
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self.optimizer.step()

# Edge-friendly topology requirements:
# 1. Avoid layers: nn.LayerNorm, nn.GroupNorm
# 2. Group by weight decay (no shared layers, no separate group for norm/skip)
# 3. Lowest channel count (prefer large channels)
# 4. Use input size (80) to derive conv1_channels (best: channels % 2 == 0)
# 5. Use input size to derive first block_out_channels == block.out_channels * (preferable % 1 or 1.3)
# 6. Use prm['num_groups'] or 1 to derive first group_out_channels == first_block.out_channels * (preferable % 1 or 1.2)
# 7. Keep blocks to under 4000 (sum(blocks.numel() * 2 <= 1.365M))
# 8. Use prm['dropout'] <= 0.03 for first block Dropout
# 9. Keep total params under 500000

# Example log:
# epoch 1, train on train_data: loss 1.7987 (target < 1.4), lr 0.01
# epoch 1, train on train_data: acc 35.41% (target > 48.4), lr 0.01
# edge: input shape [3, 80, 80] (CIFAR-10 crop), device cpu
#                          Baseline                            Best                         Proposed
# params     acc  pre   recall     f1     time  flop          params     acc  pre   recall     f1     time  flop         params     acc  pre   recall     f1     time  flop
# 200000    48.4  0.65    0.66      0.65     4.5    10.9e+07              300000    51.2  0.64    0.72      0.68     3.5    8.4e+07        240000    50.8  0.66    0.73      0.69     4.0    9.2e+07
# 250000    50.8  0.68    0.68      0.68     4.3    12.7e+07              330000    52.4  0.66    0.75      0.70     3.3    9.5e+07        260000    52.4  0.68    0.75      0.70     3.8    1.0e+08
# 280000    52.4  0.69    0.70      0.69     4.0    13.7e+07              360000    54.0  0.68    0.77      0.72     3.1    1.0e+08        280000    54.0