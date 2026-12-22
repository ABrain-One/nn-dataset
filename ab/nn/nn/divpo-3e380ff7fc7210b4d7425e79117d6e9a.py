import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        hidden_dim = int(out_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)
        self.se = SEBlock(out_channels, reduction=4)
        self.skip = (in_channels == out_channels) and (stride == 1)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)
        if self.skip:
            out = out + x
        return out

    def fuse(self):
        if isinstance(self.bn1, nn.BatchNorm2d) and isinstance(self.bn2, nn.BatchNorm2d) and isinstance(self.bn3, nn.BatchNorm2d):
            fused_bn = nn.BatchNorm2d(self.conv3.out_channels)
            fused_bn.weight = torch.nn.Parameter(self.bn3.weight)
            fused_bn.bias = torch.nn.Parameter(self.bn3.bias)
            fused_bn.running_mean = self.bn3.running_mean
            fused_bn.running_var = self.bn3.running_var
            fused_bn.eps = self.bn3.eps
            fused_bn.momentum = self.bn3.momentum

            fused_conv1 = torch.nn.Conv2d(self.conv1.in_channels, self.conv1.out_channels,
                                           kernel_size=self.conv1.kernel_size,
                                           stride=self.conv1.stride,
                                           padding=self.conv1.padding)
            fused_conv1.weight = torch.nn.Parameter(self.conv1.weight)
            fused_conv1.bias = torch.nn.Parameter(self.conv1.bias)

            fused_conv2 = torch.nn.Conv2d(self.conv2.in_channels, self.conv2.out_channels,
                                           kernel_size=self.conv2.kernel_size,
                                           stride=self.conv2.stride,
                                           padding=self.conv2.padding)
            fused_conv2.weight = torch.nn.Parameter(self.conv2.weight)
            fused_conv2.bias = torch.nn.Parameter(self.conv2.bias)

            self.conv1 = fused_conv1
            self.bn1 = None
            self.conv2 = fused_conv2
            self.bn2 = None
            self.bn3 = fused_bn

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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = Block(32, 32, expansion=1)
        self.block2 = Block(32, 32, expansion=6)
        self.block3 = Block(32, 64, stride=2)
        self.block4 = Block(64, 64, expansion=6)
        self.block5 = Block(64, 128, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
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