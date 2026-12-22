import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SELayer(out_channels, 16)
        self.stride = stride

        self.res_path = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.res_path = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = out + self.res_path(x)
        out = self.relu(out)

        out = self.se(out)
        return out

    def get_equivalent_kernel_bias(self):
        kernel = self.conv2.weight
        # kernel: groups x 1 x k x k
        kernel = kernel.transpose(0, 1)
        kernel = kernel.reshape(self.conv2.groups, -1, kernel.shape[2], kernel.shape[3])

        # bias: 1 x 1 x 1 x 1
        bias = self.bn1.weight.mul(self.bn1.bias)
        bias = bias.reshape(-1)

        if self.conv1.bias is None:
            bias = torch.zeros_like(bias)
        else:
            bias = self.conv1.bias.reshape(-1) + bias

        return kernel, bias

    def convert_to_standard_conv(self):
        kernel, bias = self.get_equivalent_kernel_bias()
        self.__delattr__('conv1')
        self.__delattr__('bn1')
        self.__delattr__('conv2')
        self.__delattr__('bn2')
        self.__delattr__('conv3')
        self.__delattr__('bn3')
        self.add_module('conv', nn.Conv2d(self.in_channels, self.out_channels,
                                          kernel_size=1, stride=self.stride, padding=0, bias=True))
        self.conv.weight.data = kernel
        self.conv.bias.data = bias

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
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
        return x * y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 64, stride=2)
        )
        self.layer1 = self._make_layer(Block, 64, 64, 3, 1)
        self.layer2 = self._make_layer(Block, 64, 128, 2, 1)
        self.layer3 = self._make_layer(Block, 128, 256, 2, 1)
        self.layer4 = self._make_layer(Block, 256, 512, 2, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = None

    def _make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = [block(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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

# Hyperparameter definition (already included in bounding box)
def supported_hyperparameters():
    return {'lr', 'momentum'}

# Calculated budget: 500000 parameters