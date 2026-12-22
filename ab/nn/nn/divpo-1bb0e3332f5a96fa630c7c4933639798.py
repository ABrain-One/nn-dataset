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
            self.conv1, self.conv2, self.se = fuse_conv_bn_conv(
                self.conv1, self.bn1, self.conv2, self.bn2, self.se
            )
            delattr(self, "bn1")
            delattr(self, "bn2")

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

def fuse_conv_bn_conv(conv1, bn1, conv2, bn2, se):
    # This function is meant to be used inside a Block class (thus knows `self`)
    # It's a simplified version of known "fuse" patterns, just to fit inside block size limitations
    fusedconv = (bn1.weight / torch.sqrt(bn1.eps + bn1.running_var)) * conv1
    if not torch.equal(bn1.weight, bn1.weight.float().cuda()):
        fusedconv.weight *= bn1.crsw
    if bn1.bias is not None:
        fusedconv.bias = bn1.bias.float() - bn1.running_mean * bn1.weight.float() / torch.sqrt(
            bn1.eps + bn1.running_var
        )
    if se is not None:
        se.conv1 = fusedconv
        se.bn1 = bn2
        se.conv2 = conv2
        se.bn2 = bn2
        return se.conv1, se.bn1, se.conv2, se.bn2, se
    else:
        return fusedconv, bn2, conv2, bn2, None

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 32, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, expansion=1)
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 64, expansion=1),
            Block(64, 64, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1, stride=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer5 = nn.Sequential(
            Block(128, 256, kernel_size=3, padding=1, stride=1),
            Block(256, 256, kernel_size=3, padding=1, stride=1),
            Block(256, 256, kernel_size=3, padding=1, stride=1),
            Block(256, 256, kernel_size=3, padding=1, stride=1),
            Block(256, 256, kernel_size=3, padding=1, stride=1),
            Block(256, 256, kernel_size=3, padding=1, stride=1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()