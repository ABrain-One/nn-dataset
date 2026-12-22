import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = self._make_layer(32, 64, stride=1, blocks=2)
        self.block2 = self._make_layer(64, 128, stride=2, blocks=2)
        self.block3 = self._make_layer(128, 256, stride=2, blocks=2)
        self.block4 = self._make_layer(256, 512, stride=2, blocks=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, stride, blocks):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.avgpool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
            self.optimizer.step()

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

def check_shape(shape):
    return shape

def get_equivalent_kernel_bias(weight, bias=None):
    if len(weight.shape) == 1:
        return weight, bias
    k1, k2, k3, k4 = weight.chunk(4, dim=0)
    bn = torch.tensor([k2.mean(), k2.std(), k4.mean(), k4.std()], requires_grad=True)
    if bias is not None:
        bn = torch.cat([bn, torch.tensor([bias.mean(), bias.std()], requires_grad=True)], dim=0)
    return bn

def get_equivalent_kernel(bn):
    bn_w, bn_b = bn.chunk(2, dim=0)
    gamma, beta, eps = bn_w
    mean, std = bn_b
    var = std.pow(2)
    it = (gamma / (eps + std)).pow(2) * var
    k1 = (gamma / (eps + std)) * ((mean / (eps + std)).pow(2) * var + mean * gamma - gamma * mean)
    k2 = gamma * (eps + std)
    k3 = gamma * (eps + std)
    k4 = (eps + std).pow(2) * var
    return torch.cat([k1, k2, k3, k4], 0)

def convert_to_equivalent_bn(weight, bias=None):
    kernel, bias = get_equivalent_kernel_bias(weight, bias)
    return get_equivalent_kernel(kernel).detach(), bias

def supported_hyperparameters():
    return {'lr', 'momentum'}