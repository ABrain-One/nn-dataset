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
        if self.bn1.weight.shape[0] == self.conv1.weight.shape[1]:
            w_conv = self.conv1.weight * (self.bn1.weight / (torch.sqrt(self.bn1.running_var + self.bn1.eps))).reshape(-1, 1, 1, 1)
            b_conv = self.bn1.bias - self.bn1.running_mean * (self.bn1.weight / (torch.sqrt(self.bn1.running_var + self.bn1.eps)))
        else:
            w_conv = self.conv1.weight
            b_conv = self.bn1.bias
        w_conv2 = self.conv2.weight * (self.bn2.weight / (torch.sqrt(self.bn2.running_var + self.bn2.eps))).reshape(-1, 1, 1, 1)
        b_conv2 = self.bn2.bias - self.bn2.running_mean * (self.bn2.weight / (torch.sqrt(self.bn2.running_var + self.bn2.eps)))
        w_conv3 = self.conv3.weight * (self.bn3.weight / (torch.sqrt(self.bn3.running_var + self.bn3.eps))).reshape(-1, 1, 1, 1)
        b_conv3 = self.bn3.bias - self.bn3.running_mean * (self.bn3.weight / (torch.sqrt(self.bn3.running_var + self.bn3.eps)))

        self.conv1 = nn.Conv2d(self.conv1.in_channels, self.conv1.out_channels, kernel_size=1, stride=1, padding=0)
        self.conv1.weight.data = w_conv + w_conv2 + w_conv3
        self.conv1.bias.data = b_conv + b_conv2 + b_conv3
        self.requires_grad_(False)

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
        b, c, _, _ = x.shape
        y = self.avg_pool(x).reshape(b, c)
        y = self.fc(y).reshape(b, c, 1, 1)
        return x * y.reshape(b, c, 1, 1)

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
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=1),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(32, 64, kernel_size=3, padding=1, stride=1, expansion=6),
            Block(64, 64, kernel_size=3, padding=1, stride=1, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1, stride=1, expansion=6),
            Block(128, 128, kernel_size=3, padding=1, stride=1, expansion=6),
            Block(128, 128, kernel_size=3, padding=1, stride=1, expansion=6),
            Block(128, 128, kernel_size=3, padding=1, stride=1, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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