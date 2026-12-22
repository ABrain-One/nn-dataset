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
            self.conv1, self.conv2, self.se = fuse_conv_bn_act(self.conv1, self.bn1, self.conv2, self.bn2, self.se)
            return True
        return False

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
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

def fuse_conv_bn_act(conv, bn, conv2, bn2, se):
    fusedconv = (nn.Conv2d(conv.in_channels, conv.out_channels, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding, groups=conv.groups, bias=True).requires_grad_(False).to(conv.weight.device))
    bn2.eval()
    bn2.rmean = bn2.running_mean
    bn2.rstddev = bn2.running_std
    fusedconv.weight.copy_(conv.weight)
    fusedconv.bias.copy_(bn.running_mean)
    fusedconv.weight.div_(bn.running_std + 1e-5)
    fusedconv.bias.mul_(bn.running_std + 1e-5)
    fusedconv.weight.mul_(bn2.weight)
    fusedconv.bias.mul_(bn2.weight)
    if se.fuse_modules():
        return fusedconv, se
    return fusedconv, bn2, se

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 32, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1, expansion=1)
        self.layer2 = nn.Sequential(
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(32, 64, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.ReLU6(inplace=True)
        )
        self.layer4 = nn.Sequential(
            Block(64, 64, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer5 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.ReLU6(inplace=True)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)
        self.fuse_flag_layer1 = False
        self.fuse_flag_layer3 = False
        self.fuse_flag_layer5 = False
        if self.fuse_flag_layer1:
            self.layer1 = torch.jit.script(self.layer1)
        if self.fuse_flag_layer3:
            self.promote_fused_block(self.layer3)
        if self.fuse_flag_layer5:
            self.promote_fused_block(self.layer5)
              
    def promote_fused_block(self, block):
        i = block.sequential_indices[0]
        block[i], block[i + 1], block[i + 2] = fuse_conv_bn_act(block[i], block[i + 1], block[i + 1], block[i + 2], block[i + 2])

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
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