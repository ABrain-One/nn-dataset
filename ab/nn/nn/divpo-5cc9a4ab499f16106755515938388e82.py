import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, planes, stride=1, downsample=None, dropout_rate=0.0):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else None
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.dropout:
            out = self.dropout(out)
        
        if self.downsample:
            identity = self.downsample(x)
        else:
            identity = x
        
        out += identity
        out = self.relu(out)
        
        return out

class ResNet(nn.Module):
    def __init__(self, block, layers, in_shape, out_shape, num_classes=10, dropout_rate=0.0):
        super(ResNet, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(in_shape[1], self.in_channels, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layers = self._make_layer(block, 64, layers[0], dropout_rate=dropout_rate)
        self.layers2 = self._make_layer(block, 128, layers[1], stride=2, dropout_rate=dropout_rate)
        self.layers3 = self._make_layer(block, 256, layers[2], stride=2, dropout_rate=dropout_rate)
        self.layers4 = self._make_layer(block, 512, layers[3], stride=2, dropout_rate=dropout_rate)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        self.apply(self._initialize_weights)

    def _make_layer(self, block, planes, blocks, stride=1, dropout_rate=0.0):
        downsample = None
        if stride != 1 or self.in_channels != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        
        layers = []
        layers.append(block(self.in_channels, planes, stride, downsample, dropout_rate=dropout_rate))
        self.in_channels = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_channels, planes, dropout_rate=dropout_rate))
        
        return nn.Sequential(*layers)

    def _initialize_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layers(x)
        x = self.layers2(x)
        x = self.layers3(x)
        x = self.layers4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x

def resnet18(in_shape, out_shape, **kwargs):
    """Constructs a ResNet-18 model.
    Args:
        pre-trained (bool): If True, uses pre-trained weights
    """
    model = ResNet(BasicBlock, [2, 2, 2, 2], in_shape, out_shape, **kwargs)
    return model

def resnet34(in_shape, out_shape, **kwargs):
    """Constructs a ResNet-34 model.
    Args:
        pre-trained (bool): If True, uses pre-trained weights
    """
    model = ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, **kwargs)
    return model

def resnet50(in_shape, out_shape, **kwargs):
    """Constructs a ResNet-50 model.
    Args:
        pre-trained (bool): If True, uses pre-trained weights
    """
    model = ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, **kwargs)
    return model

def resnet101(in_shape, out_shape, **kwargs):
    """Constructs a ResNet-101 model.
    Args:
        pre-trained (bool): If True, uses pre-trained weights
    """
    model = ResNet(BasicBlock, [3, 4, 23, 3], in_shape, out_shape, **kwargs)
    return model

def resnet152(in_shape, out_shape, **kwargs):
    """Constructs a ResNet-152 model.
    Args:
        pre-trained (bool): If True, uses pre-trained weights
    """
    model = ResNet(BasicBlock, [3, 8, 36, 3], in_shape, out_shape, **kwargs)
    return model

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.model = resnet34(in_shape, out_shape, num_classes=num_classes, dropout_rate=prm.get('dropout', 0.0))
    
    def forward(self, x):
        return self.model(x)
    
    def train_setup(self, prm):
        self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)
        )
    
    def learn(self, train_data):
        self.model.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

# Example usage:
# net = Net((3, 32, 32), (10,), {'lr': 0.01, 'momentum': 0.9}, 'cpu')
# net.train_setup({'lr': 0.01, 'momentum': 0.9})
# net.learn(train_loader)