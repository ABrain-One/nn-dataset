import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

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

        out += self.shortcut(identity)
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

        self.layer1 = nn.Sequential(*layers)
        self.avgpool1 = nn.AdaptiveAvgPool2d((8, 8))

        layers = []
        layers.append(block(self.in_channels, 32, stride=2))
        self.in_channels = 32 * block.expansion
        for _ in range(1, num_blocks[1]):
            layers.append(block(self.in_channels, 32))

        self.layer2 = nn.Sequential(*layers)
        self.avgpool2 = nn.AdaptiveAvgPool2d((4, 4))

        layers = []
        layers.append(block(self.in_channels, 64, stride=2))
        self.in_channels = 64 * block.expansion
        for _ in range(1, num_blocks[2]):
            layers.append(block(self.in_channels, 64))

        self.layer3 = nn.Sequential(*layers)
        self.avgpool3 = nn.AdaptiveAvgPool2d((2, 2))

        self.fc1 = nn.Linear(64 * block.expansion, 512)
        self.relu = nn.ReLU(inplace=True)
        if self.dropout_rate is not None:
            self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.avgpool1(out)

        out = self.layer2(out)
        out = self.avgpool2(out)

        out = self.layer3(out)
        out = self.avgpool3(out)

        out = nn.functional.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.relu(out)
        if self.dropout_rate is not None:
            out = self.dropout(out)
        out = self.fc2(out)

        return out

def resnet20(num_classes=10, dropout_rate=None):
    return ResNet(BasicBlock, [3, 3, 3], num_classes=num_classes, dropout_rate=dropout_rate)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.dropout_rate = prm.get('dropout', None)

        self.features = resnet20(num_classes=num_classes, dropout_rate=self.dropout_rate)
        self.apply_weights()

    def apply_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.features(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            self.optimizer.step()