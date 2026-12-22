import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SimpleBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1):
        super(SimpleBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)

        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_planes)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(residual)
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple[int], out_shape: tuple[int], prm: dict, device: str) -> None:
        super().__init__()
        self.device = device
        
        in_channels: int = in_shape[1]
        num_classes: int = out_shape[0]
        base_width: int = 16
        depth: int = 20

        self.in_plane = base_width * 2

        self.head = nn.Conv2d(in_channels=in_channels, out_channels=self.in_plane, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(self.in_plane)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(base_width, layers=depth // 4)
        self.layer2 = self._make_layer(base_width * 2, layers=depth // 4)
        self.layer3 = self._make_layer(base_width * 4, layers=depth // 2)
        self.layer4 = self._make_layer(base_width * 8, layers=depth // 4)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_width * 8, num_classes)

        self.drop = nn.Dropout(prm.get('dropout', 0.0)) if 'dropout' in prm else nn.Identity()

        self.train_setup(prm)

    def _make_layer(self, out_channel: int, layers: int) -> nn.Sequential:
        strides = [2] + [1] * (layers - 1)
        blocks = []
        for stride in strides:
            blocks.append(SimpleBlock(self.in_plane, out_channel, stride))
            self.in_plane = out_channel
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.head(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.drop(x)
        x = self.fc(x)

        return x

    def train_setup(self, prm: dict):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9), 
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def learn(self, train_loader: torch.utils.data.DataLoader):
        self.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
        
        return running_loss / len(train_loader)

# Please don't modify anything below this line.
# It ensures that the model can be instantiated and trained correctly.
model = Net((1, 3, 32, 32), (1, 10), {'lr': 0.01, 'momentum': 0.9}, 'cpu')