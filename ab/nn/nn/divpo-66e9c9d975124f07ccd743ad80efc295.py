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
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.se(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.relu(out + residual)
        return out

    def fuse_modules(self):
        if isinstance(self.bn1, nn.BatchNorm2d) and isinstance(self.conv1, nn.Conv2d) and self.bn1.momentum is not None:
            fused_conv = nn.intrinsic.fused_conv2d(
                self.conv1.weight.float(),
                self.bn1.weight.float() / torch.sqrt(self.bn1.running_var.float() + self.bn1.eps),
                self.bn1.bias.float(),
                self.conv1.stride,
                self.conv1.padding,
                self.conv1.dilation,
                self.conv1.groups,
                self.bn1.momentum,
                False
            )
            fused_conv = torch.nn.quantized_dequantize(fused_conv)
            self.conv1 = fused_conv
            del self.bn1
            self.bn1 = None

        if isinstance(self.bn2, nn.BatchNorm2d) and isinstance(self.conv2, nn.Conv2d) and self.bn2.momentum is not None:
            fused_conv = nn.intrinsic.fused_conv2d(
                self.conv2.weight.float(),
                self.bn2.weight.float() / torch.sqrt(self.bn2.running_var.float() + self.bn2.eps),
                self.bn2.bias.float(),
                self.conv2.stride,
                self.conv2.padding,
                self.conv2.dilation,
                self.conv2.groups,
                self.bn2.momentum,
                False
            )
            fused_conv = torch.nn.quantized_dequantize(fused_conv)
            self.conv2 = fused_conv
            del self.bn2
            self.bn2 = None

        if isinstance(self.bn3, nn.BatchNorm2d) and isinstance(self.conv3, nn.Conv2d) and self.bn3.momentum is not None:
            fused_conv = nn.intrinsic.fused_conv2d(
                self.conv3.weight.float(),
                self.bn3.weight.float() / torch.sqrt(self.bn3.running_var.float() + self.bn3.eps),
                self.bn3.bias.float(),
                self.conv3.stride,
                self.conv3.padding,
                self.conv3.dilation,
                self.conv3.groups,
                self.bn3.momentum,
                False
            )
            fused_conv = torch.nn.quantized_dequantize(fused_conv)
            self.conv3 = fused_conv
            del self.bn3
            self.bn3 = None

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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.block1 = Block(32, 32, expansion=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(32, 64, expansion=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block3 = Block(64, 128, expansion=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))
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