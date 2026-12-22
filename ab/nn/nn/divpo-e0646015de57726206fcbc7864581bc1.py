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

    def fuse_conv_bn(self):
        # Fuse conv and bn for checkpointing
        fused = (self.conv1.weight.shape[1] == 1)
        if fused:
            conv_w = self.conv1.weight.squeeze(dim=1)
            bn_rm = self.bn1.running_mean
            bn_rp = self.bn1.running_var
            bn_eps = self.bn1.eps
            bn_w = (bn_rm / torch.sqrt(bn_rp + bn_eps)).reshape(-1)
            bn_b = -bn_w * self.bn1.weight + self.bn1.bias
            conv_b = bn_b
            self.conv1 = nn.Conv2d(1, self.conv1.out_channels, kernel_size=1, stride=1, padding=0, bias=True)
            self.conv1.weight.data = conv_w * bn_w.reshape(1, -1, 1, 1)
            self.conv1.bias.data = conv_b
            self.conv2.dilation = [2]
            self.conv2.padding = [2]
            self.conv2.padding_mode = 'zeros'
            self.conv2.stride = [2, 2]
            self.conv3 = nn.Conv2d(self.conv1.out_channels, self.conv3.out_channels, kernel_size=1, stride=1, padding=0, bias=True)
            self.conv3.weight.data = self.bn3.weight.reshape(1, -1, 1, 1) * self.conv2.weight.squeeze(dim=1)
            self.conv3.bias.data = self.bn3.bias + self.conv2.bias
            self.bn1.detach_()
            self.bn2.detach_()
            self.bn3.detach_()
            del self.bn1, self.bn2, self.bn3
        return fused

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
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1, expansion=1)
        self.layer2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = Block(32, 64, kernel_size=3, padding=1, stride=1, expansion=4)
        self.layer4 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer5 = nn.Sequential(
            Block(64, 64, kernel_size=3, padding=1, stride=1, expansion=4),
            Block(64, 64, kernel_size=3, padding=1, stride=1, expansion=4),
            nn.ReLU(inplace=True)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avg_pool(x)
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