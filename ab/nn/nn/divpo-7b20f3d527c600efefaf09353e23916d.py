import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, groups, reduction, dropout_rate=0.0):
        super().__init__()
        mid_channels = out_channels // expansion
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.act2 = nn.ReLU(inplace=True)
        
        self.se = SEBlock(mid_channels, reduction)
        
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.act3 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act2(out)

        out = self.se(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += self.shortcut(identity)
        out = self.act3(out)
        out = self.dropout(out)

        return out

class SEBlock(nn.Module):
    def __init__(self, channels, reduction):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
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
        self.groups = 32
        self.reduction = 16
        self.expansion = 4
        self.drop_rate = 0.2
        self.layers = [3, 4, 6, 3]
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        
        self.in_conv = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn = nn.BatchNorm2d(64)
        self.act = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = nn.Sequential(*[
            BottleneckBlock(64, 256, stride=1, expansion=self.expansion, groups=self.groups, reduction=self.reduction, dropout_rate=self.drop_rate)
            if i == 0 else BottleneckBlock(256, 256, stride=1, expansion=self.expansion, groups=self.groups, reduction=self.reduction, dropout_rate=self.drop_rate)
            for i in range(self.layers[0])
        ])
        
        self.layer2 = nn.Sequential(*[
            BottleneckBlock(256, 512, stride=2, expansion=self.expansion, groups=self.groups, reduction=self.reduction, dropout_rate=self.drop_rate)
            if i == 0 else BottleneckBlock(512, 512, stride=1, expansion=self.expansion, groups=self.groups, reduction=self.reduction, dropout_rate=self.drop_rate)
            for i in range(self.layers[1])
        ])
        
        self.layer3 = nn.Sequential(*[
            BottleneckBlock(512, 1024, stride=2, expansion=self.expansion, groups=self.groups, reduction=self.reduction, dropout_rate=self.drop_rate)
            if i == 0 else BottleneckBlock(1024, 1024, stride=1, expansion=self.expansion, groups=self.groups, reduction=self.reduction, dropout_rate=self.drop_rate)
            for i in range(self.layers[2])
        ])
        
        self.layer4 = nn.Sequential(*[
            BottleneckBlock(1024, 2048, stride=2, expansion=self.expansion, groups=self.groups, reduction=self.reduction, dropout_rate=self.drop_rate)
            if i == 0 else BottleneckBlock(2048, 2048, stride=1, expansion=self.expansion, groups=self.groups, reduction=self.reduction, dropout_rate=self.drop_rate)
            for i in range(self.layers[3])
        ])
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(2048, num_classes)
        
        self.train_setup(prm)

    def forward(self, x):
        x = self.in_conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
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