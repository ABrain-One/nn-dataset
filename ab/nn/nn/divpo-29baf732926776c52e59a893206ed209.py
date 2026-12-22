import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic Residual Block
class ResBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, hidden_channels, stride=1):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != hidden_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(hidden_channels * self.expansion)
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

# Main Network Class
class Net(nn.Module):
    def __init__(self, in_shape: tuple[int], out_shape: tuple[int], prm: dict[str, float], device: str) -> None:
        super().__init__()
        self.device = device

        in_channels = in_shape[1]
        num_classes = out_shape[0]
        base_width = 16
        depth = [2, 2, 2]  # Number of resblocks per group
        self.depth_sum = sum(depth)

        # First convolutional layer
        self.conv_stem = nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn_stem = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Building residual groups
        self.layer1 = self._make_layer(base_width, 64, depth[0])
        self.layer2 = self._make_layer(64, 128, depth[1], stride=2)
        self.layer3 = self._make_layer(128, 256, depth[2], stride=2)

        # Final fully connected layer
        self.fc = nn.Linear(256 * ResBlock.expansion, num_classes)

        # Dropout layer (optional)
        self.dropout = nn.Dropout(prm.get('dropout', 0.0))

        # Initialization
        self.apply(self.weight_init_default)

    @staticmethod
    def weight_init_default(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight.data)
        elif isinstance(m, nn.BatchNorm2d):
            m.bias.data.fill_(0)
            m.weight.data.fill_(1)

    def _make_layer(self, in_channels: int, hidden_channels: int, blocks: int, stride: int = 1) -> nn.Sequential:
        strides = [stride] + [1]*(blocks-1)
        layers = []
        for stride in strides:
            layers.append(ResBlock(in_channels, hidden_channels, stride))
            in_channels = hidden_channels * ResBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = nn.functional.avg_pool2d(x, x.size()[3])
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.dropout(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm['lr'], 
            momentum=prm['momentum'], 
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def learn(self, train_loader):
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

# Usage example:
# net = Net((batch_size, 3, 32, 32), (10,), {'lr': 0.01, 'momentum': 0.9}, 'cpu')
# net.train_setup({'lr': 0.01, 'momentum': 0.9})
# net.learn(train_loader)