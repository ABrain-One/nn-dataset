import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEModule(out_channels, 16)
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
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
        out = self.se(out)

        out = out + self.skip(x)
        out = self.relu(out)
        return out

class SEModule(nn.Module):
    def __init__(self, channels, reduction):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.avg_pool(x)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return x * out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2)
        )
        self.layer1 = self._make_layer(128, 128, 3, 1, 2)
        self.layer2 = self._make_layer(128, 256, 3, 1, 2, expansion=6)
        self.layer3 = self._make_layer(256, 512, 3, 1, 2, expansion=6)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride, num_repeat, expansion=6):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion))
        for _ in range(1, num_repeat):
            layers.append(Block(out_channels, out_channels, 1, expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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

    def get_complexity(self, input_size):
        parameters = 0
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                parameters += layer.weight.nelement()
        complexity = parameters * input_size ** 2
        return complexity

    def is_within_budget(self, input_size, params_limit):
        complexity = self.get_complexity(input_size)
        return complexity <= params_limit

    def adjust_resolution(self, input_size):
        while not self.is_within_budget(input_size, 500000):
            for layer in [self.stem, self.layer1, self.layer2, self.layer3]:
                for block in layer:
                    if isinstance(block, Block):
                        if block.conv2.kernel_size[0] > 1:
                            block.conv2.kernel_size = (block.conv2.kernel_size[0] - 1, block.conv2.kernel_size[1])
                            block.bn2 = nn.BatchNorm2d(block.conv2.out_channels)
                        elif block.se.fc1.kernel_size[0] > 1:
                            block.se.fc1 = nn.Conv2d(block.se.fc1.in_channels, block.se.fc1.out_channels // 2, kernel_size=1, padding=0)
                            block.se.fc2 = nn.Conv2d(block.se.fc2.in_channels // 2, block.se.fc2.out_channels, kernel_size=1, padding=0)
                            block.se.sigmoid = nn.Sigmoid()
                            break
                else:
                    continue
                break
        return input_size

    def get_best_channels(self, params_left):
        best_channels = None
        best_error = float('inf')
        for layer in [self.stem, self.layer1, self.layer2, self.layer3]:
            for block in layer:
                if isinstance(block, Block):
                    out_channels = block.conv3.out_channels
                    params = block.conv1.weight.nelement() + block.bn1.weight.nelement() + block