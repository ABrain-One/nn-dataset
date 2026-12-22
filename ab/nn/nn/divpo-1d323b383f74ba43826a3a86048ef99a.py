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
            fused_bn.weight = self.bn2.weight
            fused_bn.bias = self.bn2.bias
            fused_bn.running_mean = self.bn2.running_mean
            fused_bn.running_var = self.bn2.running_var
            fused_bn.eps = self.bn2.eps
            fused_bn.momentum = self.bn2.momentum
            fused_bn.training = self.bn2.training
            return fused_bn
        return None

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
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        kernel_size = 3
        padding = 1
        stride = 1
        expansion = 1

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.layer1 = Block(128, 128, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion)
        self.layer2 = nn.Sequential(
            Block(128, 128, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion),
            Block(128, 128, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion)
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(256, 256, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion),
            Block(256, 256, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion),
            Block(256, 256, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion)
        )
        self.layer5 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, kernel_size=kernel_size, padding=padding, stride=stride, expansion=expansion),
            nn.Dropout(p=0.3)
        )

        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avg_pool(x)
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