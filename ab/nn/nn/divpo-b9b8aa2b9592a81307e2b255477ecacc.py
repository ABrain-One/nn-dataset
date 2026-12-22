import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * self.expansion)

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

        if hasattr(self, 'shortcut'):
            identity = self.shortcut(x)

        out += identity
        out = self.relu(out)
        
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, dropout_rate=None):
        super(ResNet, self).__init__()
        self.in_channels = 64
        self.dropout_rate = dropout_rate

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        layers = []
        layers.append(block(self.in_channels, 64, stride=1))
        self.in_channels = 64 * block.expansion
        for i in range(1, sum(num_blocks)):
            layers.append(block(self.in_channels, 64))

        self.layer1 = nn.Sequential(*layers)

        layers = []
        layers.append(block(self.in_channels, 128, stride=2))
        self.in_channels = 128 * block.expansion
        for i in range(1, num_blocks[1]):
            layers.append(block(self.in_channels, 128))

        self.layer2 = nn.Sequential(*layers)

        layers = []
        layers.append(block(self.in_channels, 256, stride=2))
        self.in_channels = 256 * block.expansion
        for i in range(1, num_blocks[2]):
            layers.append(block(self.in_channels, 256))

        self.layer3 = nn.Sequential(*layers)

        layers = []
        layers.append(block(self.in_channels, 512, stride=2))
        self.in_channels = 512 * block.expansion
        for i in range(1, num_blocks[3]):
            layers.append(block(self.in_channels, 512))

        self.layer4 = nn.Sequential(*layers)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        if self.dropout_rate is not None:
            self.dropout = nn.Dropout(dropout_rate)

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
        
        if hasattr(self, 'dropout'):
            out = self.dropout(out)

        out = self.fc(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        num_blocks = [2, 2, 2, 2]  # Example configuration for ResNet-18
        dropout_rate = prm.get('dropout', None)

        self.resnet = ResNet(BasicBlock, num_blocks, num_classes=num_classes, dropout_rate=dropout_rate)
        
        self.apply(lambda m: setattr(m, "device", self.device))

    def forward(self, x):
        return self.resnet(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9), 
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

# Usage example:
# net = Net((1, 32, 32), (10,), {'lr': 0.01, 'momentum': 0.9}, device='cuda')
# net.train_setup({'lr': 0.01, 'momentum': 0.9})
# net.learn(train_loader)