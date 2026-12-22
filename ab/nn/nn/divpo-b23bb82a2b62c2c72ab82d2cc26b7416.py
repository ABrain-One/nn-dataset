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

    def fuse_conv_bn(self):
        # Fuse conv and bn for checkpointing
        fusedconv = (
            nn.Conv2d(
                self.conv1.in_channels,
                self.conv2.out_channels,
                kernel_size=self.conv1.kernel_size,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                bias=True,
            ).requires_grad_(False)
        )
        # Prepare filters
        w_conv = self.conv1.weight.clone().reshape(self.conv1.out_channels, -1)
        w_bn = self.bn1.weight.reshape(-1, 1)
        b_bn = self.bn1.bias
        # Factor out scaling and offset
        w_conv.mul_(w_bn)
        b_conv = b_bn - w_bn.mul(self.conv1.weight).sum(dim=1).div(self.bn1.eps)
        # Apply transformation
        w_conv.add_(self.conv2.weight.mul(self.bn2.weight).view(self.conv2.weight.shape[0], -1).t())
        b_conv.add_(self.bn2.bias)
        fusedconv.weight.copy_(w_conv)
        fusedconv.bias.copy_(b_conv)
        return fusedconv

    def exit(self):
        return self.se.exit

class SEBlock(nn.Module):
    def __init__(self, channel):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channel, channel // 16, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // 16, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.squeeze(x)
        z = z.view(z.size(0), -1)
        z = self.excitation(z).view(x.size(0), -1, 1, 1)
        return x * z.expand_as(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = Block(32, 32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(32, 64, stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block3 = Block(64, 64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=1)
        self.block4 = Block(64, 128)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fuse = None ## REPLACE WITH THE CORRECT CODE HERE
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.kaiming_uniform_(p)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))
        x = self.avgpool(self.pool4(self.block4(x)))
        if self.fuse is not None:
            x = self.fuse(x)
        x = x.view(x.size(0), -1)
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