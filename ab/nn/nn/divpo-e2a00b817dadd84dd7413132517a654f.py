import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        if in_channels == out_channels and stride == 1:
            self.residual = nn.Sequential()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.in_channels == self.out_channels and self.stride == 1:
            return self.relu(self.conv(x) + self.residual(x))
        else:
            return self.relu(self.conv(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, expansion=6),
            Block(32, 64, stride=2),
            Block(64, 64, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        self.layer1 = Block(64, 128, stride=2, expansion=6)
        self.layer2 = self._make_layer(128, 256, 3, stride=2, expansion=6)
        self.layer3 = self._make_layer(256, 512, 3, stride=2, expansion=6)
        self.layer4 = self._make_layer(512, 512, 3, stride=2, expansion=6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride, expansion):
        layers = [Block(in_channels, out_channels, stride, expansion)]
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, expansion=expansion))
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

# Estimated total parameters
#                        Block (3x3)     stem      layer1      layer2      layer3      layer4
# ---------------------------------------------------------------
#       (32, 32, 32, 3)           -        432       864        864        864        864
#       (32, 64, 64, 6)        29184       864       864        864        864        864
#      (64, 128, 128, 6)       69632       864       864        864        864        864
#     (128, 256, 256, 6)      139264       864       864        864        864        864
#     (256, 512, 512, 6)      278528       864       864        864        864        864
# ---------------------------------------------------------------
# Total Estimate: 649716