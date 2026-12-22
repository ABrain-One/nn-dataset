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
        if isinstance(self.bn1, nn.BatchNorm2d) and isinstance(self.bn2, nn.BatchNorm2d):
            fused_bn = nn.BatchNorm2d(self.conv2.out_channels)
            fused_bn.weight = torch.nn.Parameter(self.bn2.weight.clone())
            fused_bn.bias = torch.nn.Parameter(self.bn2.bias.clone())
            fused_bn.running_mean = self.bn2.running_mean.clone()
            fused_bn.running_var = self.bn2.running_var.clone()
            fused_bn.eps = self.bn2.eps
            fused_bn.momentum = self.bn2.momentum

            fused_conv = torch.nn.Conv2d(self.conv1.in_channels, self.conv2.out_channels,
                                         kernel_size=self.conv1.kernel_size,
                                         stride=self.conv1.stride,
                                         padding=self.conv1.padding,
                                         dilation=self.conv1.dilation,
                                         groups=self.conv1.groups,
                                         bias=True)

            fused_conv.weight = torch.nn.Parameter(self.conv1.weight.clone())
            fused_conv.bias = torch.nn.Parameter(self.bn1.running_mean.clone() * self.bn1.weight.clone() /
                                                 (self.bn1.running_std.clone() + self.bn1.eps) +
                                                 self.bn1.bias.clone() +
                                                 self.conv1.bias.clone() - self.bn2.running_mean.clone() *
                                                 self.bn2.weight.clone() / (self.bn2.running_std.clone() +
                                                                              self.bn2.eps))

            self.conv1 = fused_conv
            self.bn1 = fused_bn

            del self.conv2
            del self.bn2
            del self.se

            self.conv2 = fused_bn
            self.bn2 = fused_bn
            self.se = SEBlock(self.conv2.out_channels)

class SEBlock(nn.Module):
    def __init__(self, channel):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // 16, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // 16, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, expansion=1.5),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.module_list = [self.stem,
                            Block(128, 256),
                            Block(256, 256),
                            nn.MaxPool2d(kernel_size=2, stride=2),
                            Block(256, 512),
                            nn.Sequential(
                                Block(512, 512, expansion=1.5),
                                nn.MaxPool2d(kernel_size=2, stride=2)
                            ),
                            Block(512, 512),
                            nn.MaxPool2d(kernel_size=2, stride=2)
                            ]
        for i in range(len(self.module_list) - 1, 0, -1):
            if isinstance(self.module_list[i], nn.Sequential) and isinstance(self.module_list[i - 1], Block):
                self.module_list.insert(i, nn.ReplicationPad2d(1))
            if isinstance(self.module_list[i], nn.MaxPool2d) and i > 1 and isinstance(self.module_list[i - 2],
                                                                                      nn.ReplicationPad2d):
                self.module_list.insert(i - 1, nn.ReplicationPad2d(1))
        self.flow = nn.Sequential(*self.module_list)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(6 * 6 * 512, num_classes)
        self.to(device)

    def forward(self, x):
        x = self.flow(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()