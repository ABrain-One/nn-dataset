import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block for residual learning
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False)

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

class ResNet(nn.Module):
    def __init__(self, block, layers, in_shape, out_shape, num_classes, dropout_rate=0.0):
        super(ResNet, self).__init__()
        self.in_channels = 64
        self.in_shape = in_shape
        self.dropout_rate = dropout_rate

        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.conv1 = nn.Conv2d(in_channels, self.in_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(512 * block.expansion, num_classes)

        self.apply(self._init_weights)

    def _make_layer(self, block, out_channels, blocks, stride):
        layers = []
        layers.append(block(self.in_channels, out_channels, stride))
        self.in_channels = out_channels * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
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
        x = self.classifier(x)

        return x

class Net(ResNet):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__(
            BasicBlock,
            [2, 2, 2, 2],
            in_shape,
            out_shape,
            num_classes=int(out_shape[0]),
            dropout_rate=prm.get('dropout', 0.3)
        )
        self.device = device
        self.criteria = (nn.CrossEntropyLoss(),)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

def resnet18(in_shape, out_shape, num_classes, dropout_rate=0.0):
    return ResNet(BasicBlock, [2, 2, 2, 2], in_shape, out_shape, num_classes, dropout_rate)

def resnet34(in_shape, out_shape, num_classes, dropout_rate=0.0):
    return ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, num_classes, dropout_rate)

def resnet50(in_shape, out_shape, num_classes, dropout_rate=0.0):
    return ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, num_classes, dropout_rate, 32, 64)

def resnet101(in_shape, out_shape, num_classes, dropout_rate=0.0):
    return ResNet(BasicBlock, [3, 4, 23, 3], in_shape, out_shape, num_classes, dropout_rate)

def resnet152(in_shape, out_shape, num_classes, dropout_rate=0.0):
    return ResNet(BasicBlock, [3, 8, 36, 3], in_shape, out_shape, num_classes, dropout_rate)

def resnext50_32x4d(in_shape, out_shape, num_classes, dropout_rate=0.0):
    pass

def resnext101_32x8d(in_shape, out_shape, num_classes, dropout_rate=0.0):
    pass

def wide_resnet50_2(in_shape, out_shape, num_classes, dropout_rate=0.0):
    pass

def wide_resnet101_2(in_shape, out_shape, num_classes, dropout_rate=0.0):
    pass