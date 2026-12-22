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

    def fuse_modules(self, mod_list, mode):
        if mode == 'fuse':
            for i in range(len(mod_list) - 1):
                conv = mod_list[i].conv
                bn = mod_list[i].bn
                mod_list[i].conv = None
                mod_list[i].bn = None
                mod_list[i + 1].conv = nn.Conv2d(
                    conv.in_channels,
                    conv.out_channels,
                    kernel_size=conv.kernel_size,
                    stride=conv.stride,
                    padding=conv.padding
                ).to(bn.weight.device)
                mod_list[i + 1].conv.weight.data = conv.weight.data
                mod_list[i + 1].conv.bias.data = conv.bias.data + bn.bias.data
                mod_list[i + 1].bn = bn.to(bn.weight.device)
                mod_list[i + 1].bn.weight.data = bn.weight.data
                mod_list[i + 1].bn.bias.data = bn.bias.data
                mod_list[i + 1].bn.running_mean.data = bn.running_mean.data
                mod_list[i + 1].bn.running_var.data = bn.running_var.data
        elif mode == 'fuse_relu':
            for i in range(len(mod_list) - 1):
                mod_list[i + 1].relu = mod_list[i].relu
                mod_list[i].conv = None
                mod_list[i].bn = None
                mod_list[i].relu = None
        else:
            raise NotImplementedError

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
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
            Block(in_channels, 32, padding=1),
            Block(32, 32, padding=1, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(32, 32, padding=1, stride=1, expansion=1),
            Block(32, 32, padding=1, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            Block(32, 64, padding=1, stride=1, expansion=1),
            Block(64, 64, padding=1, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, padding=1, stride=1, expansion=1),
            Block(128, 128, padding=1, stride=1, expansion=1),
            Block(128, 128, padding=1, stride=1, expansion=1),
            Block(128, 128, padding=1, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)
        self.to(device)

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