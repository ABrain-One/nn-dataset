import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, hidden_channels, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)

        self.conv3 = nn.Conv2d(hidden_channels, hidden_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(hidden_channels * self.expansion)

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
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if hasattr(self, 'shortcut'):
            identity = self.shortcut(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, dropout_rate=None):
        super(ResNet, self).__init__()
        self.in_channels = 64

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
        self.in_channels = 64 * block.expansion
        layers.append(block(self.in_channels, 128, stride=2))
        self.in_channels = 128 * block.expansion
        for i in range(1, num_blocks[1]):
            layers.append(block(self.in_channels, 128))

        self.layer2 = nn.Sequential(*layers)

        layers = []
        self.in_channels = 128 * block.expansion
        layers.append(block(self.in_channels, 256, stride=2))
        self.in_channels = 256 * block.expansion
        for i in range(1, num_blocks[2]):
            layers.append(block(self.in_channels, 256))

        self.layer3 = nn.Sequential(*layers)

        layers = []
        self.in_channels = 256 * block.expansion
        layers.append(block(self.in_channels, 512, stride=2))
        self.in_channels = 512 * block.expansion
        for i in range(1, num_blocks[3]):
            layers.append(block(self.in_channels, 512))

        self.layer4 = nn.Sequential(*layers)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        if dropout_rate is not None:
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
        super(Net, self).__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        self.resnet = ResNet(Bottleneck, [2, 2, 2, 2], self.num_classes, dropout_rate=prm.get('dropout', None))
        self.apply(self._initialize_weights)

    def _initialize_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight.data, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight.data, 0, 0.01)
            m.bias.data.zero_()

    def forward(self, x):
        return self.resnet(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])

    def learn(self, train_data):
        self.train()
        for inputs, targets in train_data:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

# Example usage:
# model = Net(in_shape=(1, 32, 32), out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device=torch.device('cpu'))
# model.train_setup(prm={'lr': 0.01, 'momentum': 0.9})
# model.learn(train_loader)