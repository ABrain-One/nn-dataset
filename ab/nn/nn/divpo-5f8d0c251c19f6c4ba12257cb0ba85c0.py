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
            conv1_w = self.conv1[0].weight.mean(1).mean(1).unsqueeze(1).unsqueeze(1)
            conv1_b = self.conv1[0].bias
        else:
            conv1_w = self.conv1.weight.mean(1).mean(1).unsqueeze(1).unsqueeze(1)
            conv1_b = self.conv1.bias
        conv2_w = self.conv2.weight
        conv2_b = self.conv2.bias
        conv3_w = self.conv3.weight * self.bn3.weight.reshape(1, -1, 1, 1)
        conv3_b = self.bn3.bias + self.conv3.bias
        fused_conv_w = conv1_w * conv2_w * conv3_w
        fused_conv_b = conv1_b + conv2_b * conv3_w + conv3_b
        fused_bn = self.bn1.fuse_with(self.bn2)
        fused_bn._weight = fused_bn._weight * fused_conv_w.mean(1).mean(1).mean(1)
        fused_bn._bias = fused_bn._bias + fused_conv_b
        self.conv1 = nn.Conv2d(fused_bn.num_features, fused_bn.num_features, kernel_size=1, stride=1, padding=0)
        self.conv1.weight = nn.Parameter(fused_conv_w)
        self.conv1.bias = nn.Parameter(fused_conv_b)
        self.conv2 = nn.Conv2d(fused_bn.num_features, fused_bn.num_features, kernel_size=fused_conv_w.shape[2], stride=fused_conv_w.shape[2], padding=fused_conv_w.shape[2]//2)
        self.conv2.weight = fused_bn.weight
        self.conv2.bias = fused_bn.bias
        self.bn1 = None
        self.bn2 = None
        self.bn3.weight = nn.Parameter(self.bn3.weight * fused_conv_w.mean(1).mean(1).mean(1))
        self.bn3.bias = nn.Parameter(self.bn3.bias + fused_conv_b)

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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 32, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, expansion=1, stride=1)
        self.layer2 = Block(32, 64, expansion=4, stride=2)
        self.layer3 = Block(64, 128, expansion=4, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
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