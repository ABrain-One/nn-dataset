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

class MiniResNet(nn.Module):
    def __init__(self, block, num_blocks, in_channels, num_classes=10, dropout_rate=None):
        super(MiniResNet, self).__init__()
        self.in_planes = 64

        self.stem = nn.Conv2d(in_channels, self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        if dropout_rate is not None:
            self.dropout = nn.Dropout(dropout_rate)
        else:
            self.dropout = None

    def _make_layer(self, block, planes, num_blocks, stride=1):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for str in strides:
            layers.append(block(self.in_planes, planes, str))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.stem(x)
        out = self.bn(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        if self.dropout is not None:
            out = self.dropout(out)
        out = self.fc(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple[int, int, int], out_shape: tuple[int], 
                 prm: dict[str, float], device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        
        self.in_channels: int = in_shape[1]
        self.num_classes: int = out_shape[0]
        self.depth: tuple[int, int, int, int] = (2, 2, 2, 2)  # Example arch
        self.dropout_rate: float | None = prm.get("dropout", None)

        self.resnet = MiniResNet(SimpleBlock, self.depth, self.in_channels, self.num_classes, self.dropout_rate)
        
        self.learning_rate: float = prm["lr"]
        self.momentum: float = prm["momentum"]

        self.criterion = nn.CrossEntropyLoss()

    @torch.jit.unused
    def init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)
        elif isinstance(m, nn.Linear) or isinstance(m, nn.LSTM):
            nn.init.xavier_uniform_(m.weight.data)
            m.bias.data.fill_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnet(x)

    def train_setup(self, prm: dict[str, float]):
        self.apply(self.init_weights)
        self.to(self.device)

        self.optimiser = torch.optim.SGD(
            self.parameters(), 
            lr=self.learning_rate, 
            momentum=self.momentum,
            nesterov=True,
        )

    def learn(self, data_loader: torch.utils.data.DataLoader):
        self.train()
        
        running_loss = 0.0
        for i, data in enumerate(data_loader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimiser.zero_grad()
            
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimiser.step()

            running_loss += loss.item()
            
        avg_loss = running_loss / i
        return avg_loss
    
    @torch.no_grad()
    def evaluate(self, dataloader: torch.utils.data.DataLoader) -> float:
        self.eval()
        total, correct = 0, 0
        for images, labels in dataloader:
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        return correct / total