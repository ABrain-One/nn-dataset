import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block for residual learning
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Identity()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False)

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
    def __init__(self, block, layers, in_shape, out_shape, num_classes, dropout_rate, device):
        super(ResNet, self).__init__()
        self.device = device
        self.in_planes = 64

        self.in_conv = nn.Conv2d(in_shape[1], self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)
        
        self.layer1 = self._make_layer(blocks=layers[0], planes=64, stride=1)
        self.layer2 = self._make_layer(blocks=layers[1], planes=128, stride=2)
        self.layer3 = self._make_layer(blocks=layers[2], planes=256, stride=2)
        self.layer4 = self._make_layer(blocks=layers[3], planes=512, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self.apply(self._init_weights)

    def _make_layer(self, blocks, planes, stride):
        layers = [BasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes * BasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes))
        return nn.Sequential(*layers)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.in_conv(x)
        x = self.bn(x)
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

class Net(ResNet):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__(
            block=BasicBlock,
            layers=[3, 4, 6, 3],
            in_shape=in_shape,
            out_shape=out_shape,
            num_classes=int(out_shape[0]),
            dropout_rate=prm.get('dropout', 0.3),
            device=device
        )
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.1), 
            momentum=prm.get('momentum', 0.9), 
            weight_decay=prm.get('weight_decay', 1e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def resnet18(in_shape, out_shape, num_classes, dropout_rate, device):
    return ResNet(BasicBlock, [2, 2, 2, 2], in_shape, out_shape, num_classes, dropout_rate, device)

def resnet34(in_shape, out_shape, num_classes, dropout_rate, device):
    return ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, num_classes, dropout_rate, device)

def resnet50(in_shape, out_shape, num_classes, dropout_rate, device):
    Bottleneck = type('Bottleneck', (nn.Module,), dict(expansion=2, __init__=lambda _, in_c, out_c, s: nn.Sequential(
        nn.Conv2d(in_c, out_c // 2, 1, bias=False),
        nn.BatchNorm2d(out_c // 2),
        nn.ReLU(True),
        nn.Conv2d(out_c // 2, out_c // 2, 3, stride=s, padding=1, bias=False),
        nn.BatchNorm2d(out_c // 2),
        nn.ReLU(True),
        nn.Conv2d(out_c // 2, out_c, 1, bias=False),
        nn.BatchNorm2d(out_c)
    ), forward=lambda _, x: x + self.shortcut(x)))
    return ResNet(Bottleneck, [3, 4, 6, 3], in_shape, out_shape, num_classes, dropout_rate, device)

def resnet101(in_shape, out_shape, num_classes, dropout_rate, device):
    return resnet50(Bottleneck, [3, 4, 23, 3], in_shape, out_shape, num_classes, dropout_rate, device)

def resnet152(in_shape, out_shape, num_classes, dropout_rate, device):
    return resnet50(Bottleneck, [3, 8, 36, 3], in_shape, out_shape, num_classes, dropout_rate, device)