import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SimpleBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1):
        super(SimpleBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(planes, planes * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes * self.expansion)

        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )
            
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += self.shortcut(x) if hasattr(self, 'shortcut') else x
        out = self.relu(out)
        return out

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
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

        out += self.shortcut(x)
        out = self.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, in_channels=3, dropout_rate=None):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self.dropout = nn.Dropout(dropout_rate) if dropout_rate is not None else nn.Identity()

    def _make_layer(self, block, planes, num_blocks, stride=1):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple[int, int, int], out_shape: tuple[int], prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        
        in_channels: int = in_shape[1]
        num_classes: int = out_shape[0]
        base_architecture: str = prm.get("base", "resnet18")
        dropout_rate: float | None = prm.get("dropout", None)
        
        if base_architecture == "resnet18":
            num_blocks = [2, 2, 2, 2]
            self.resnet = ResNet(SimpleBlock, num_blocks, in_channels=in_channels, num_classes=num_classes, dropout_rate=dropout_rate)
        elif base_architecture == "resnet34":
            num_blocks = [3, 4, 6, 3]
            self.resnet = ResNet(SimpleBlock, num_blocks, in_channels=in_channels, num_classes=num_classes, dropout_rate=dropout_rate)
        elif base_architecture == "resnet50":
            num_blocks = [3, 4, 6, 3]
            self.resnet = ResNet(Bottleneck, num_blocks, in_channels=in_channels, num_classes=num_classes, dropout_rate=dropout_rate)
        elif base_architecture == "resnet101":
            num_blocks = [3, 4, 23, 3]
            self.resnet = ResNet(Bottleneck, num_blocks, in_channels=in_channels, num_classes=num_classes, dropout_rate=dropout_rate)
        elif base_architecture == "resnet152":
            num_blocks = [3, 8, 36, 3]
            self.resnet = ResNet(Bottleneck, num_blocks, in_channels=in_channels, num_classes=num_classes, dropout_rate=dropout_rate)
        else:
            raise ValueError(f"Unsupported base architecture: {base_architecture}")
        
        self.criteria = (nn.CrossEntropyLoss(),)
        self.learning_rate = prm.get("lr", 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnet(x)

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=prm.get("momentum", 0.9))

    def learn(self, train_dataloader: torch.utils.data.DataLoader) -> None:
        self.train()
        running_loss = 0.0
        for data in train_dataloader:
            inputs, targets = data
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, targets)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

        print(f"Avg loss: {running_loss / len(train_dataloader)}")