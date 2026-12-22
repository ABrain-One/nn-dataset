import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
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
    def __init__(self, block, num_blocks, num_classes, in_shape, dropout_rate=None):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.device = in_shape[-1]
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(num_blocks[0], 64, 1)
        self.layer2 = self._make_layer(num_blocks[1], 128, 2)
        self.layer3 = self._make_layer(num_blocks[2], 256, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        if dropout_rate is not None:
            self.dropout = nn.Dropout(dropout_rate)

        self.classifier = nn.Linear(256, num_classes)

        self.apply(self.weight_init)

    def _make_layer(self, blocks, out_planes, stride):
        strides = [stride] + [1]*(blocks-1)
        layers = []
        for stride in strides:
            layers += [BasicBlock(self.in_planes, out_planes, stride)]
            self.in_planes = out_planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)

        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        
        if hasattr(self, 'dropout'):
            out = self.dropout(out)

        out = self.classifier(out)
        return out

    @staticmethod
    def weight_init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight.data)
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()

class Net(ResNet):
    def __init__(self, in_shape, out_shape, prm, device):
        self.in_shape = in_shape
        self.device = device
        num_classes = int(out_shape[0])
        num_blocks = [2, 2, 2]
        dropout_rate = prm.get('dropout', None)
        super(Net, self).__init__(BasicBlock, num_blocks, num_classes, in_shape, dropout_rate)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss(),)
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

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout'}

# Usage example:
# model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device='cuda')
# model.train_setup(prm)
# model.learn(train_data)