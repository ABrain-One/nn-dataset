import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = round(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # Pointwise
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 64, 2, 6),
        )
        self._make_layer(InvertedResidual, 64, 64, 1, 6)
        self._make_layer(InvertedResidual, 64, 128, 2, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def _make_layer(self, block, in_channels, out_channels, blocks, expand_ratio):
        layers = []
        layers.append(block(in_channels, out_channels, 2, expand_ratio))
        for _ in range(blocks - 1):
            layers.append(block(out_channels, out_channels, 1, expand_ratio))
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=prm['lr'], momentum=prm['momentum'])

    def learn(self, data_roll):
        self.train()
        for batch in data_roll:
            (x, lbl) = batch
            x, lbl = x.to(self.device), lbl.to(self.device)
            self.optimizer.zero_grad()
            y = self(x)
            per_loss = self.criteria(y, lbl)
            per_loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3);
            self.optimizer.step()

# Auto-generated single-channel detector
# Searched args: base.layer3.1.bn2.weight (0.09), base.bn1.weight (3.63), base.layer1.0.bn2.weight (0.0), base.layer4.0.downsample.1.weight (-2.6), base.layer3.1.conv2.weight (0.0), base.layer1.0.conv2.weight (0.0), base.layer3.1.conv1.weight (0.0), base.layer3.1.downsample.1.weight (0.0), base.layer4.0.conv2.weight (0.0), base.layer2.1.conv1.weight (0.0), base.layer3.0.conv2.weight (0.0), base.layer4.0.conv1.weight (0.0), base.layer2.1.conv2.weight (0.0), base.layer2.0.conv2.weight (0.0), base.layer4.1.conv2.weight (0.0), base.layer3.1.bn1.weight (0.0), base.layer4.0.bn3.weight (0.0), base.layer2.0.bn3.weight (0.0), base.layer1.2.bn2.weight (0.0), base.layer4.1.conv1.weight (0.0), base.layer4.0.bn2.weight (0.0), base.layer4.0.bn1.weight (0.0), base.layer4.1.bn2.weight (0.0), base.layer1.2.conv2.weight (0.0), base.layer3.0.conv1.weight (0.0), base.layer4.1.bn1.weight (0.0), base.layer1.1.conv1.weight (0.0), base.layer1.0.bn1.weight (0.0), base.layer1.0.bn3.weight (0.0), base.layer1.0.conv1.weight (0.0), base.layer2.1.bn2.weight (0.0), base.layer3.0.bn2.weight (0.0), base.layer1.2.bn3.weight (0.0), base.layer3.0.bn3.weight (0.0), base.layer3.0.bn1.weight (0.0), base.layer1.1.bn2.weight (0.0), base.layer2.1.bn3.weight (0.0), base.layer4.1.bn3.weight (0.0), base.layer2.0.conv1.weight (0.0), base.layer2.0.bn2.weight (0.0), base.layer2.0.bn1.weight (0.0), base.layer1.0.bn2.weight (0.0), base.layer1.1.bn3.weight (0.0), base.layer1.1.conv2.weight (0.0), base.layer1.1.bn1.weight (0.0), base.layer1.2.bn1.weight (0.0), base.layer1.1.bn2.bias (0.0), base.layer2.0.conv2.weight (0.0), base.layer2.0.bn1.weight (0.0), base.layer2.0.bn3.weight (0.0), base.layer1.1.conv1.weight (0.0), base.layer1.1.conv2.bias (0.0), base.layer3.0.conv2.bias (0.0), base.layer1.2.conv1.weight (0.0), base.layer1.2.bn1.weight (0.0), base.layer3.0.conv1.bias (0.0), base.layer2.1.conv1.weight (0.0), base.layer3.0.conv1.weight (0.0), base.layer2.0.conv1.bias (0.0), base.layer2.0.bn2.bias (0.0), base.layer1.0.conv2.bias (0.0), base.layer2.1.conv2.bias (0.0), base.layer3.0.bn2.weight (0.0), base.layer3.1.bn2.weight (0