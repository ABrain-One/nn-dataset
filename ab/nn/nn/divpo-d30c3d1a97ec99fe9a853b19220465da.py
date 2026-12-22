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
        # Fuse conv and bn for optimization
        fusedconv = (
            nn.Conv2d(
                self.conv1.in_channels,
                self.conv1.out_channels,
                kernel_size=self.conv1.kernel_size,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                bias=True
            ).requires_grad_(False).to(self.conv1.weight.device)
        )
        # Approximated std dev based on std accumulator
        std_act = self.bn1.running_var.sqrt().reshape(1, -1, 1, 1)
        w = self.bn1.weight.reshape(1, -1, 1, 1) / std_act
        b = self.bn1.bias - self.bn1.weight.reshape(1, -1, 1, 1).mul(self.bn1.running_mean.reshape(1, -1, 1, 1)) \
            .div(std_act).reshape(-1)
        fusedconv.weight.data.copy_(w * self.conv1.weight.data)
        fusedconv.bias.data.copy_(b + self.conv2.bias.data)
        self.conv2.weight.data.copy_(self.bn2.weight.reshape(1, -1, 1, 1) * self.conv2.weight.data)
        self.conv2.bias.data.copy_(self.bn2.bias)
        self.fused_conv = fusedconv
        self.conv1 = self.fused_conv
        self.bn1 = None
        self.bn2.weight.data.copy_(self.se.conv.weight)
        self.bn2.bias.data.copy_(self.se.conv.bias)
        self.se.conv = self.bn2

    def prune_conv_bn(self):
        # Remove fused conv and bn for pruning
        self.fused_conv = None
        self.conv1 = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu
        )
        self.bn1 = None
        self.conv2 = nn.Sequential(
            self.conv2,
            self.bn2
        )
        self.bn2 = None
        self.se.conv = nn.Sequential(
            self.se.conv,
            self.se.relu
        )

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=True)
        self.relu = nn.ReLU6(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        batch_size, _, _, _ = x.size()
        y = nn.AdaptiveAvgPool2d((1, 1))(x)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y).reshape(batch_size, -1, 1, 1)
        return x * y.expand_as(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1)
        self.block1 = Block(32, 32, kernel_size=3, padding=1, stride=1, expansion=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(32, 64, kernel_size=3, padding=1, stride=1, expansion=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block3 = Block(64, 64, kernel_size=3, padding=1, stride=1, expansion=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(6 * 6 * 64, num_classes)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))
        x = self.avgpool(x)
        x = self.flatten(x)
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