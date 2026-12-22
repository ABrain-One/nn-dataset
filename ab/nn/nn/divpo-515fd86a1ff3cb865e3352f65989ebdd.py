import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic residual block
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, self.expansion*out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*out_channels)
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

# Main network class
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, dropout_rate=0.0):
        super(ResNet, self).__init__()
        self.in_channels = 64
        self.dropout_rate = dropout_rate
        # First convolutional layer
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Stack of residual blocks
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        # Global average pooling and fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)
    
    def _make_layer(self, block, planes, blocks, stride):
        layers = []
        layers.append(block(self.in_channels, planes, stride))
        self.in_channels = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_channels, planes))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        if self.dropout_rate > 0:
            x = self.dropout(x)
        x = self.fc(x)
        return x

# Function to create different ResNet architectures
def ResNet18(num_classes=10, dropout_rate=0.0):
    model = ResNet(ResidualBlock, [2, 2, 2, 2], num_classes=num_classes, dropout_rate=dropout_rate)
    return model

def ResNet34(num_classes=10, dropout_rate=0.0):
    model = ResNet(ResidualBlock, [3, 4, 6, 3], num_classes=num_classes, dropout_rate=dropout_rate)
    return model

def ResNet50(num_classes=10, dropout_rate=0.0):
    model = ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, dropout_rate=dropout_rate)
    return model

def Bottleneck(expansion, in_channels, out_channels, stride=1):
    layers = []
    layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False))
    layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False))
    layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.Conv2d(out_channels, out_channels * expansion, kernel_size=1, bias=False))
    layers.append(nn.BatchNorm2d(out_channels * expansion))
    
    shortcut = nn.Sequential()
    if stride != 1 or in_channels != out_channels * expansion:
        shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * expansion, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels * expansion)
        )
    
    return nn.Sequential(*layers)

class BottleneckBlock(nn.Module):
    expansion = 4
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(BottleneckBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        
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
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

# Main net class that supports dynamic architecture selection
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels correctly
        num_classes = int(out_shape[0])
        
        # Select architecture based on hyperparameters
        num_blocks = prm.get('num_blocks', [2, 2, 2, 2])
        dropout_rate = prm.get('dropout', 0.0)
        arch = prm.get('arch', 'resnet18')
        
        if arch == 'resnet18':
            self.model = ResNet18(num_classes=num_classes, dropout_rate=dropout_rate)
        elif arch == 'resnet34':
            self.model = ResNet34(num_classes=num_classes, dropout_rate=dropout_rate)
        elif arch == 'resnet50':
            self.model = ResNet50(num_classes=num_classes, dropout_rate=dropout_rate)
        else:
            raise ValueError(f"Unsupported architecture: {arch}")
        
        # Initialize the model and move to device
        self.model.to(self.device)
    
    def forward(self, x):
        return self.model(x)
    
    def train_setup(self, prm):
        self.to(self.device)
        criterion = nn.CrossEntropyLoss().to(self.device)
        lr = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        weight_decay = prm.get('weight_decay', 0.0)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
        self.criteria = (criterion,)
    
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

# Example usage:
# in_shape = (3, 32, 32)  # Channels-first format
# out_shape = (10,)       # 10 classes for CIFAR-10
# device = 'cuda' if torch.cuda.is_available() else 'cpu'
# prm = {
#     'lr': 0.1,
#     'momentum