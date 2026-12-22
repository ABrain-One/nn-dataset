import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 32, expansion=6),
            Block(32, 64, stride=2, expansion=6)
        )
        self.layer1 = self._make_layer(64, 64, 3, 1, 16)
        self.layer2 = self._make_layer(64, 128, 3, 2, 16)
        self.layer3 = self._make_layer(128, 256, 3, 2, 16)
        self.layer4 = self._make_layer(256, 512, 3, 2, 16)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.lrn = nn.Parameter(torch.tensor(prm.get('lrn_value', 1.0)))

        self.momentum = prm.get('momentum', 0.9)

        self._init_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride, repeat):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion=1))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, expansion=1))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=self.momentum,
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

    def apply_lrn(self, x):
        # Local Response Normalization (LRN)
        # This is a simplified version of the original LRN, but it should be enough for this task
        # The original LRN has five parameters (alpha, beta, k, n, and size), but we'll use the default values for simplicity
        # alpha = 1.0, beta = 0.75, k = 1.0, n = 5, size = 5 (the window size)
        # The formula for LRN is out = x / (k + (avg(x ** 2) ** beta) * alpha)
        # Since we're applying it in-place, we'll use an in-place version of avg_pool2d to save memory
        # The LRN should be applied over the depth (channel) dimension, so we'll use a 1x1 window and stride 1
        # The divisor is (size * size * in_channels) to account for the window size and number of channels
        divisor = (5 * 5 * x.size(1))
        return torch.nn.functional.avg_pool2d(x ** 2, kernel_size=1, stride=1, padding=0) ** (0.75 / divisor) * x

    def forward_with_lrn(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.apply_lrn(x)
        x = self.layer2(x)
        x = self.apply_lrn(x)
        x = self.layer3(x)
        x = self.apply_lrn(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x