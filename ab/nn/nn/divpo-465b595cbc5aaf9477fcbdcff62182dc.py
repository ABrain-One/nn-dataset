import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = in_channels * expansion
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if identity.shape == out.shape:
            out += identity
        return self.relu(out)

    def fuse(self):
        # Fuse batch norm and conv/relu
        def _fuse_bn_tensor(conv, bn):
            # Moving mean and var
            bn_mean = bn.running_mean
            bn_var = bn.running_var
            gamma = bn.weight
            beta = bn.bias
            eps = bn.eps

            # Fuse conv and bn
            bn_std = torch.sqrt(bn_var + eps)
            t = (conv.weight / bn_std).view(conv.out_channels, 1, 1, 1)
            t = gamma.view(conv.out_channels, 1, 1, 1) * t
            t = beta.view(conv.out_channels, 1, 1, 1) - bn_mean.view(conv.out_channels, 1, 1, 1) * t
            return t

        def _fuse_bn_into_conv(conv, bn):
            # Fuse bn into conv
            t = _fuse_bn_tensor(conv, bn)
            conv.weight.data.mul_(t)
            conv.bias.data.add_(bn.bias.data)
            conv.bias.data.mul_(t)

        _fuse_bn_into_conv(self.conv1, self.bn1)
        _fuse_bn_into_conv(self.conv3, self.bn3)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.block1 = Block(32, 32)
        self.block2 = Block(32, 64, 2)
        self.block3 = Block(64, 128, 2)
        self.block4 = Block(128, 256, 2)
        self.block5 = Block(256, 256, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)
        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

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