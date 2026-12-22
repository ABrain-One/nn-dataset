import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != self.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, self.expansion * out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * out_channels)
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
        self.in_channels = 16
        self.dropout_rate = dropout_rate

        self.conv1 = nn.Conv2d(3, 16, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        layers = []
        layers.append(block(self.in_channels, 16, stride=1))
        self.in_channels = 16 * block.expansion
        for _ in range(1, num_blocks[0]):
            layers.append(block(self.in_channels, 16))

        self.layers1 = nn.Sequential(*layers)

        layers = []
        layers.append(block(self.in_channels, 32, stride=2))
        self.in_channels = 32 * block.expansion
        for _ in range(1, num_blocks[1]):
            layers.append(block(self.in_channels, 32))

        self.layers2 = nn.Sequential(*layers)

        layers = []
        layers.append(block(self.in_channels, 64, stride=2))
        self.in_channels = 64 * block.expansion
        for _ in range(1, num_blocks[2]):
            layers.append(block(self.in_channels, 64))

        self.layers3 = nn.Sequential(*layers)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)
        
        if self.dropout_rate is not None:
            self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layers1(out)
        out = self.layers2(out)
        out = self.layers3(out)

        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        
        if self.dropout_rate is not None:
            out = self.dropout(out)
        
        out = self.fc(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.drop_rate = prm.get('dropout', None)
        
        self.resnet = ResNet(ResidualBlock, [2, 2, 2], num_classes=int(out_shape[0]), dropout_rate=self.drop_rate)
        
    def forward(self, x):
        return self.resnet(x)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.loss_fn = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)
        
    def learn(self, data_loader):
        self.train()
        for images, labels in data_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            predictions = self(images)
            loss = self.loss_fn(predictions, labels)
            loss.backward()
            self.optimizer.step()

# Usage example
# net = Net((batch_size, 3, 32, 32), (1, 10), {'lr': 0.01, 'momentum': 0.9}, device='cpu')
# net.train_setup({'lr': 0.01, 'momentum': 0.9})
# net.learn(train_dataloader)