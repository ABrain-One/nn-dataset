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

    def fuse(self):
        if isinstance(self.conv1, nn.Conv2d) and isinstance(self.bn1, (nn.BatchNorm2d, nn.GroupNorm)):
            fused = nn.utils.fuse_conv_bn_weights(self.conv1, self.bn1)
            self.conv1, self.bn1 = fused[0], fused[1]
        if isinstance(self.conv2, nn.Conv2d) and isinstance(self.bn2, (nn.BatchNorm2d, nn.GroupNorm)):
            fused = nn.utils.fuse_conv_bn_weights(self.conv2, self.bn2)
            self.conv2, self.bn2 = fused[0], fused[1]
        if isinstance(self.conv3, nn.Conv2d) and isinstance(self.bn3, (nn.BatchNorm2d, nn.GroupNorm)):
            fused = nn.utils.fuse_conv_bn_weights(self.conv3, self.bn3)
            self.conv3, self.bn3 = fused[0], fused[1]
        if self.se is not None:
            self.se.conv.weight = self.se.conv.weight.half()
            self.se.conv.bias = self.se.conv.bias.half()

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
        b, c, _, _ = x.shape
        out = self.squeeze(x)
        out = out.view(b, c)
        out = self.excitation(out).view(b, c, 1, 1)
        return out * x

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
        self.block1 = Block(32, 32, expansion=1)
        self.block2 = Block(32, 32, expansion=1)
        self.block3 = Block(32, 64, kernel_size=3, padding=1, stride=1)
        self.block4 = Block(64, 64, expansion=1)
        self.block5 = Block(64, 64, expansion=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        hidden_dim = 64 * 6 * 6
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.fuse_constants = [True, 3, 0.5]

    def forward(self, x):
        for module in self.stem:
            x = module(x)
        x = self.pool(self.block1(x))
        x = self.pool(self.block2(x))
        x = self.block3(x)
        x = self.pool(self.block4(x))
        x = self.block5(x)
        x = self.pool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()