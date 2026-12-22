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
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_channels)
        self.skip = (in_channels == out_channels) and (stride == 1)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)
        if self.skip:
            out = out + x
        return self.relu(out)

    def fuse_modules(self):
        if isinstance(self.conv1, nn.Sequential):
            conv1_w = self.conv1[0].weight.mean(1).view(self.conv1[0].in_channels, 1, 1)
            conv1_b = self.conv1[0].bias
        else:
            conv1_w = self.conv1.weight.mean(1).view(self.conv1.in_channels, 1, 1)
            conv1_b = self.conv1.bias
        if isinstance(self.conv2, nn.Sequential):
            conv2_w = self.conv2[0].weight * self.conv2[1].weight.reshape(self.conv2[1].in_channels, 1, 1)
            conv2_b = self.conv2[0].bias * self.conv2[1].weight.mean(1) + self.conv2[0].bias * self.conv2[1].bias
        else:
            conv2_w = self.conv2.weight * self.conv2.weight.mean(1).view(self.conv2.in_channels, 1, 1)
            conv2_b = self.conv2.bias
        if isinstance(self.conv3, nn.Sequential):
            conv3_w = self.conv3[0].weight.mean(1).view(self.conv3[0].in_channels, 1, 1)
            conv3_b = self.conv3[0].bias
        else:
            conv3_w = self.conv3.weight.mean(1).view(self.conv3.in_channels, 1, 1)
            conv3_b = self.conv3.bias
        fused_conv_w = conv1_w + conv2_w + conv3_w
        fused_conv_b = conv1_b + conv2_b + conv3_b
        fused_conv = nn.Conv2d(self.conv1.in_channels, self.conv3.out_channels, kernel_size=3, padding=1, bias=True)
        fused_conv.weight.data = fused_conv_w
        fused_conv.bias.data = fused_conv_b
        fused_bn1 = self.bn1
        fused_bn2 = self.bn2.fuse_modules()
        fused_bn3 = self.bn3
        self.__class__ = type(self.__class__.__name__, (object,), {k: (fused_conv if k == 'conv' else v) for k, v in self.__dict__.items() if k not in ['conv1', 'conv2', 'conv3', 'bn1', 'bn2', 'bn3']})
        self.conv = fused_conv
        self.bn1 = fused_bn1
        self.bn2 = fused_bn2
        self.bn3 = fused_bn3
        del self.conv1, self.conv2, self.conv3

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = Block(32, 32, expansion=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(32, 64, expansion=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block3 = Block(64, 128, expansion=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        vdim = 128 * 6 * 6
        self._dropout = prm.get('dropout', 0.0)
        self.classifier = nn.Linear(vdim, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        if self._dropout > 0:
            x = nn.Dropout(self._dropout)(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        lr = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=momentum)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()