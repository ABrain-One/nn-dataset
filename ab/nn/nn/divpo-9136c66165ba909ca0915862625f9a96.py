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
        self.stride = stride

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out if self.stride == 1 else self.relu(self.se(out))
        return out

    def fuse_modules(self):
        if all(hasattr(m, "fuse_modules") for m in (self.bn1, self.bn2, self.bn3, self.se)):
            self.conv1, self.conv2, self.conv3 = fuse_conv_bn_conv_bn_conv(
                self.conv1, self.bn1, self.conv2, self.bn2, self.conv3, self.bn3
            )
            self.se.fuse_modules()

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

def fuse_conv_bn_conv_bn_conv(conv1, bn1, conv2, bn2, conv3, bn3):
    f1 = bn1.clone()
    f1.weight.data = torch.sqrt(bn1.weight.data ** 2 / (bn1.eps + bn1.running_var))
    f1.bias.data = bn1.bias.data / (bn1.eps + bn1.running_var) ** 0.5
    conv1.weight.data = conv1.weight.data * f1.weight.unsqueeze(-1).unsqueeze(-1)
    conv1._fuse_from_conv_bn(conv1, f1)

    f2 = bn2.clone()
    f2.weight.data = torch.sqrt(bn2.weight.data ** 2 / (bn2.eps + bn2.running_var))
    f2.bias.data = bn2.bias.data / (bn2.eps + bn2.running_var) ** 0.5
    conv2.weight.data = conv2.weight.data * f2.weight.unsqueeze(-1).unsqueeze(-1)
    conv2._fuse_from_conv_bn(conv2, f2)

    return conv1, conv2, conv3

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 32, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1, expansion=1)
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fuse_layers = prm.get('fuse', False)
        if self.fuse_layers: self.layer3.fuse_modules()
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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