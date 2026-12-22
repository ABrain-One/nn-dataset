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
        out += self.shortcut(identity)
        out = self.relu(out)
        return out

# Main network class: ResNet
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, dropout_rate=None):
        super(ResNet, self).__init__()
        self.in_channels = 64
        self.dropout_rate = dropout_rate
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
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
    
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, planes, stride))
            self.in_channels = planes * block.expansion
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
        if self.dropout_rate is not None:
            x = self.dropout(x)
        x = self.fc(x)
        return x

# Function to create different ResNet architectures
def ResNet18(num_classes=10, dropout_rate=None):
    return ResNet(ResidualBlock, [2, 2, 2, 2], num_classes=num_classes, dropout_rate=dropout_rate)

def ResNet34(num_classes=10, dropout_rate=None):
    return ResNet(ResidualBlock, [3, 4, 6, 3], num_classes=num_classes, dropout_rate=dropout_rate)

def ResNet50(num_classes=10, dropout_rate=None):
    Bottleneck.expansion = 4
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, dropout_rate=dropout_rate)

def ResNet101(num_classes=10, dropout_rate=None):
    Bottleneck.expansion = 4
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, dropout_rate=dropout_rate)

def ResNet152(num_classes=10, dropout_rate=None):
    Bottleneck.expansion = 4
    return ResNet(Bottleneck, [3, 8, 36, 3], num_classes=num_classes, dropout_rate=dropout_rate)

class Bottleneck(nn.Module):
    expansion = 4
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(Bottleneck, self).__init__()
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = int(in_shape[1])  # channels-first (batch, channels, height, width) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        num_layers = prm.get('num_layers', 18)  # Default to ResNet18
        dropout_rate = prm.get('dropout', None)
        
        if num_layers == 18:
            self.model = ResNet18(num_classes=num_classes, dropout_rate=dropout_rate)
        elif num_layers == 34:
            self.model = ResNet34(num_classes=num_classes, dropout_rate=dropout_rate)
        elif num_layers == 50:
            self.model = ResNet50(num_classes=num_classes, dropout_rate=dropout_rate)
        elif num_layers == 101:
            self.model = ResNet101(num_classes=num_classes, dropout_rate=dropout_rate)
        elif num_layers == 152:
            self.model = ResNet152(num_classes=num_classes, dropout_rate=dropout_rate)
        else:
            raise ValueError("Unsupported number of layers")
        
        self.model = self.model.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
    
    def forward(self, x):
        return self.model(x)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)  # Add weight decay if used
        )
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

# Example usage:
# model = Net((batch_size, 3, 32, 32), (batch_size, 10), {'lr': 0.1, 'momentum': 0.9, 'num_layers': 18}, 'cuda' if torch.cuda.is_available() else 'cpu')
# model.train_setup({'lr': 0.1, 'momentum': 0.9, 'num_layers': 18})
# model.learn(train_loader)