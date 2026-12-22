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
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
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
    def __init__(self, block, num_blocks, in_shape, out_shape, num_classes, prm, device, dropout_rate=0.0):
        super(ResNet, self).__init__()
        self.device = device
        self.in_planes = 64

        self.in_channels = in_shape[1]
        self.conv1 = nn.Conv2d(self.in_channels, self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(512 * block.expansion, num_classes)

        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9), 
            weight_decay=prm.get('weight_decay', 0.0)
        )
        
        self.to(self.device)

    def _make_layer(self, block, planes, blocks, stride):
        layers = []
        layers.append(block(self.in_planes, planes, stride))
        self.in_planes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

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
        out = torch.flatten(out, 1)
        out = self.dropout(out)
        out = self.classifier(out)

        return out

    def train_setup(self, prm):
        self.to(self.device)
    
    def learn(self, train_data):
        self.train()
        running_loss = 0.0
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

        print(f"Training loss: {running_loss / len(train_data)}")

class Net(ResNet):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__(
            BasicBlock, [2, 2, 2, 2], in_shape, out_shape, int(out_shape[0]), 
            prm, device, dropout_rate=prm.get('dropout', 0.3)
        )

def resnet18(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet34(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet50(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet101(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet152(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet18_500k_params(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet34_500k_params(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet50_500k_params(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet101_500k_params(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def resnet152_500k_params(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)