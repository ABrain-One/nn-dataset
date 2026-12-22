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
        fused_conv = nn.Conv2d(
            self.conv1.in_channels,
            self.conv2.out_channels,
            kernel_size=self.conv1.kernel_size,
            stride=self.conv1.stride,
            padding=self.conv1.padding,
            bias=True
        ).requires_grad_(False)

        # Copy filters over
        fused_conv.weight[:, :self.conv1.weight.shape[1]] = self.conv1.weight
        # Copy spatial stats over
        fused_conv.weight.copy_(self.bn1.weight.view(self.bn1.weight.shape[0], 1, 1, 1).repeat(1,
                                                                                                   self.conv1.weight.shape[1],
                                                                                                   1,
                                                                                                   1))
        fused_conv.bias = torch.nn.Parameter(
            self.bn1.running_mean.clone().detach() - self.bn1.weight.view(-1) * self.bn1.running_var.clone().detach() /
            self.bn1.eps.sqrt() - self.bn1.bias.clone().detach())

        # Copy residual params over
        fused_conv.weight.copy_(self.conv2.weight)
        if self.conv2.bias is not None:
            fused_conv.bias.copy_(self.conv2.bias)

        self.conv1.weight.copy_(fused_conv.weight)
        self.conv1.bias.copy_(fused_conv.bias if fused_conv.bias is not None else None)
        self.conv1.reset_parameters()
        del self.conv2, self.bn1, self.bn2, self.se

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
            Block(in_channels, 32, expansion=1),
            Block(32, 32, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1)
        self.layer2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(32, 64, kernel_size=3, padding=1, stride=1),
            Block(64, 64, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1, stride=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fuse_layer()  # Fuse conv-bn for checkpointing savings
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)
        self.dropout = nn.Dropout(p=0.5) if prm['dropout'] else None

    def fuse_layer(self):
        # This is a dummy method that will be implemented by the script.
        # It's responsible for fusion of consecutive Conv+BN layers with BN before ReLU.
        pass

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        lr = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=momentum)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()