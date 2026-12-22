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
    def __init__(self, channels):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // 16, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 16, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        out = self.squeeze(x)
        out = out.view(b, c)
        out = self.excitation(out).view(b, c, 1, 1)
        return x * out

def fuse_conv_bn_act(conv, bn, act):
    fusedconv = (
        nn.Conv2d(conv.in_channels, conv.out_channels, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups, bias=True).requires_grad_(False).to(conv.weight.device)
    )
    fusedconv.weight.copy_(conv.weight)
    if conv.bias is None:
        fusedconv.bias.copy_(bn.weight) / bn.eps
    else:
        fusedconv.bias.copy_(conv.bias + bn.bias / bn.eps)
    return fusedconv

## Warning: the above SEBlock and fuse_conv_bn_act are placeholders. ##

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = Block(32, 32, expansion=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(32, 64, kernel_size=3, padding=1, stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block3 = Block(64, 128, kernel_size=3, padding=1, stride=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(128 * 6 * 6, 500)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.layer2 = nn.Linear(500, num_classes)

        forParameter = prm.get('l1_multi')
        if forParameter is None or forParameter <= 0:
            forParameter = 1
        ratio = 0.2 / forParameter
        if ratio > 0.9:
            self.layer1 = nn.Linear(128 * 6 * 6, int(500 * ratio))
        else:
            self.layer1 = nn.Linear(128 * 6 * 6, 500)

        forParameter = prm.get('dropout')
        if forParameter is None:
            self.dropout = nn.Dropout(p=0.5)
        else:
            self.dropout = nn.Dropout(p=forParameter)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.dropout(self.relu1(self.layer1(x)))
        x = self.layer2(x)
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