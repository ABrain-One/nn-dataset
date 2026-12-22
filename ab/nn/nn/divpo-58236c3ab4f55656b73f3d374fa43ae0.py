import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic residual block
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

# Main network class
class ResNet(nn.Module):
    def __init__(self, block, layers, in_shape, out_shape, num_classes=10, dropout_rate=0.0):
        super(ResNet, self).__init__()
        self.in_channels = 64
        
        # First convolutional layer
        self.conv1 = nn.Conv2d(in_shape[1], self.in_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual blocks
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Global average pooling and fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        self.dropout = nn.Dropout(dropout_rate)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion)
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        for i in range(1, blocks):
            layers.append(block(out_channels * block.expansion, out_channels))

        self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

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
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        return x

# Function to create different ResNet architectures
def resnet18(in_shape, out_shape, **kwargs):
    model = ResNet(BasicBlock, [2, 2, 2, 2], in_shape, out_shape, **kwargs)
    return model

def resnet34(in_shape, out_shape, **kwargs):
    model = ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, **kwargs)
    return model

def resnet50(in_shape, out_shape, **kwargs):
    model = ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, expansion=4, **kwargs)
    return model

def resnet101(in_shape, out_shape, **kwargs):
    model = ResNet(BasicBlock, [3, 4, 23, 3], in_shape, out_shape, expansion=4, **kwargs)
    return model

def resnet152(in_shape, out_shape, **kwargs):
    model = ResNet(BasicBlock, [3, 8, 36, 3], in_shape, out_shape, expansion=4, **kwargs)
    return model

# Net class that includes all required methods
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = int(in_shape[1])  # channels-first (batch, channels, height, width)
        num_classes = int(out_shape[0])
        # Create a ResNet-18 model
        self.model = resnet18(in_shape, (num_classes,), dropout_rate=prm.get('dropout', 0.0)).to(device)
        self.apply(lambda m: m.to(device))  # Ensure all modules are on the correct device

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)  # Add weight decay if needed
        )

    def learn(self, train_data):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = running_loss / len(train_data)
        acc = 100 * correct / total
        return avg_loss, acc

# Example usage:
# in_shape = (3, 32, 32)  # channels-first
# out_shape = (10,)
# device = 'cuda' if torch.cuda.is_available() else 'cpu'
# model = Net(in_shape, out_shape, {'lr': 0.01, 'momentum': 0.9}, device)
# model.train_setup({'lr': 0.01, 'momentum': 0.9})
# # Assuming train_data is a DataLoader
# # model.learn(train_data)