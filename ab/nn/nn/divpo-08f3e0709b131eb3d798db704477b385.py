import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SimpleBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(SimpleBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

class SimpleCNN(nn.Module):
    def __init__(self, in_shape: tuple[int], num_classes: int, base_width: int = 16, depth: int = 20, **kwargs) -> None:
        super().__init__()
        assert len(in_shape) == 4, "Input shape should be (batch, channels, height, width)"
        
        self.in_channels = in_shape[1]
        self.base_width = base_width
        self.width = self._compute_width()

        self.conv_stem = nn.Conv2d(self.in_channels, self.width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn_stem = nn.BatchNorm2d(self.width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(self.width, self.width * 4, blocks=depth // 4)
        self.layer2 = self._make_layer(self.width * 4, self.width * 8, blocks=depth // 4)
        self.layer3 = self._make_layer(self.width * 8, self.width * 16, blocks=depth // 2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.width * 16, num_classes)

        self._initialize_weights()

    def _make_layer(self, in_channels: int, out_channels: int, blocks: int) -> nn.Sequential:
        layers = []
        layers.append(SimpleBlock(in_channels, out_channels, stride=2))
        in_channels = out_channels * SimpleBlock.expansion
        for _ in range(1, blocks):
            layers.append(SimpleBlock(in_channels, out_channels))

        return nn.Sequential(*layers)

    def _compute_width(self) -> int:
        return int(self.base_width * self._get_width_mult())

    def _get_width_mult(self) -> float:
        return 1.0

    def _initialize_weights(self) -> None:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

class Net(SimpleCNN):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(
            in_shape=in_shape,
            num_classes=out_shape[0],
            base_width=16,
            depth=20
        )
        self.device = device

    def forward(self, x):
        return super().forward(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, targets in train_data:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

# Usage example:
# net = Net(in_shape=(1, 3, 32, 32), out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device=torch.device("cpu"))
# net.train_setup(prm={'lr': 0.01, 'momentum': 0.9})
# net.learn(train_data)