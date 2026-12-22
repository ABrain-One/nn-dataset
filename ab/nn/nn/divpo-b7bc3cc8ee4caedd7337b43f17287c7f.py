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
        self.skip = (stride == 1) and (in_channels == out_channels)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)
        if self.skip:
            out = out + x
        return out

    def fuse_modules(self):
        if isinstance(self.conv1, nn.Conv2d) and isinstance(self.bn1, (nn.BatchNorm2d, nn.GroupNorm)):
            fused_conv = nn.utils.fuse_conv_bn_eval(self.conv1, self.bn1)
            fused_experts = nn.Sequential(fused_conv, self.relu)
            return fused_experts
        elif isinstance(self.conv1, (nn.BatchNorm2d, nn.GroupNorm)) and isinstance(self.bn1, nn.Conv2d):
            fused_conv = nn.utils.fuse_conv_bn_eval(self.bn1, self.conv1)
            fused_experts = nn.Sequential(self.relu, fused_conv)
            return fused_experts
        elif isinstance(self.conv1, nn.Conv2d) and isinstance(self.bn1, nn.Conv2d):
            fused_conv1 = nn.utils.fuse_conv_bn_eval(self.conv1, self.bn1)
            fused_conv2 = nn.utils.fuse_conv_bn_eval(fused_conv1, self.relu)
            return fused_conv2
        return None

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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 32, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = Block(32, 32, expansion=1)
        self.block2 = Block(32, 32, expansion=1)
        self.block3 = Block(32, 64, kernel_size=3, padding=1, stride=1)
        self.block4 = Block(64, 64, expansion=1)
        self.block5 = Block(64, 64, expansion=1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = nn.functional.relu(x, inplace=True)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.block3(x)
        x = self.block4(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.block5(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        lr = float(prm.get('lr', 0.01))
        momentum = float(prm.get('momentum', 0.9))
        self.optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=momentum)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.forward(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()