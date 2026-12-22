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
        if isinstance(self.bn1, nn.BatchNorm2d) and isinstance(self.conv1, nn.Conv2d) and self.conv1.padding == 0:
            fused_conv = nn.utils.fuse_modules(self, ['conv1', 'bn1'], inplace=False)
            self.conv1 = fused_conv[0]
            self.bn1 = fused_conv[1]
        if isinstance(self.bn2, nn.BatchNorm2d) and isinstance(self.conv2, nn.Conv2d) and self.conv2.padding == 0:
            fused_conv = nn.utils.fuse_modules(self, ['conv2', 'bn2'], inplace=False)
            self.conv2 = fused_conv[0]
            self.bn2 = fused_conv[1]
        if isinstance(self.bn3, nn.BatchNorm2d) and isinstance(self.conv3, nn.Conv2d) and self.conv3.padding == 0:
            fused_conv = nn.utils.fuse_modules(self, ['conv3', 'bn3'], inplace=False)
            self.conv3 = fused_conv[0]
            self.bn3 = fused_conv[1]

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
        self.layer1 = Block(32, 32, expansion=1)
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=1),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(32, 64, expansion=1),
            Block(64, 64, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(64, 128, expansion=1),
            Block(128, 128, expansion=1),
            Block(128, 128, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fuse_layers()
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self.dropout = prm.get('dropout', 0.5)
        self.dropout_value = getattr(self.classifier, "dropout", 0.5)

    def fuse_layers(self):
        # Fuse consecutive ReLU6/MaxPool2d pairs
        if isinstance(self.layer2, nn.Sequential):
            if isinstance(self.layer2[0], nn.ReLU6) and isinstance(self.layer2[1], nn.MaxPool2d):
                self.layer2.fuse_modules()
            elif isinstance(self.layer2[1], nn.ReLU6) and isinstance(self.layer2[0], nn.MaxPool2d):
                self.layer2._modules = collections.OrderedDict(reversed(list(self.layer2._modules.items())))
                self.layer2.fuse_modules()
                self.layer2._modules = collections.OrderedDict(reversed(list(self.layer2._modules.items())))

        for block in [self.layer1, self.layer3, self.layer4]:
            if isinstance(block, Block):
                block.fuse_modules()

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        if self.dropout_value > 0:
            x = nn.Dropout(p=self.dropout_value)(x)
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