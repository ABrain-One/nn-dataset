import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * self.expansion)

        self.downsample = downsample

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

class ResNet(nn.Module):
    def __init__(self, block, layers, in_shape, out_shape, num_classes, prm, device):
        super(ResNet, self).__init__()
        self.device = device
        self.inplanes = 64
        self.conv1 = nn.Conv2d(in_shape[1], self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(block, 64, layers[0], 1)
        self.layer2 = self._make_layer(block, 128, layers[1], 2)
        self.layer3 = self._make_layer(block, 256, layers[2], 2)
        self.layer4 = self._make_layer(block, 512, layers[3], 2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self.dropout = nn.Dropout(prm.get('dropout', 0.0))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, out_channels * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, out_channels, stride, downsample))
        self.inplanes = out_channels * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.inplanes, out_channels))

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
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        return x

class Net(ResNet):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__(
            BasicBlock, [2, 2, 2, 2], in_shape, out_shape, int(out_shape[0]), prm, device
        )

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)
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

def resnet18(in_shape, out_shape, num_classes, pretrained=False, **kwargs):
    """Constructs a ResNet-18 model."""
    model = ResNet(BasicBlock, [2, 2, 2, 2], in_shape, out_shape, num_classes, **kwargs)
    if pretrained:
        raise ValueError("Pretrained models are not supported.")
    return model

def resnet34(in_shape, out_shape, num_classes, pretrained=False, **kwargs):
    """Constructs a ResNet-34 model."""
    model = ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, num_classes, **kwargs)
    if pretrained:
        raise ValueError("Pretrained models are not supported.")
    return model

def resnet50(in_shape, out_shape, num_classes, pretrained=False, **kwargs):
    """Constructs a ResNet-50 model."""
    model = ResNet(BasicBlock, [3, 4, 6, 3], in_shape, out_shape, num_classes, **kwargs)
    if pretrained:
        raise ValueError("Pretrained models are not supported.")
    return model

def resnet101(in_shape, out_shape, num_classes, pretrained=False, **kwargs):
    """Constructs a ResNet-101 model."""
    model = ResNet(BasicBlock, [3, 4, 23, 3], in_shape, out_shape, num_classes, **kwargs)
    if pretrained:
        raise ValueError("Pretrained models are not supported.")
    return model

def resnet152(in_shape, out_shape, num_classes, pretrained=False, **kwargs):
    """Constructs a ResNet-152 model."""
    model = ResNet(BasicBlock, [3, 8, 36, 3], in_shape, out_shape, num_classes, **kwargs)
    if pretrained:
        raise ValueError("Pretrained models are not supported.")
    return model

def get_model(model_name, in_shape, out_shape, num_classes, pretrained=False, **kwargs):
    if model_name == "resnet18":
        return resnet18(in_shape, out_shape, num_classes, pretrained, **kwargs)
    elif model_name == "resnet34":
        return resnet34(in_shape, out_shape, num_classes, pretrained, **kwargs)
    elif model_name == "resnet50":
        return resnet50(in_shape, out_shape, num_classes, pretrained, **kwargs)
    elif model_name == "resnet101":
        return resnet101(in_shape, out_shape, num_classes, pretrained, **kwargs)
    elif model_name == "resnet152":
        return resnet152(in_shape, out_shape, num_classes, pretrained, **kwargs)
    else:
        raise ValueError(f"Model {model_name} not recognized.")

class ModelFactory:
    def __init__(self, model_name="resnet18"):
        self.model_name = model_name

    def create_model(self, in_shape, out_shape, prm, device):
        num_classes = int(out_shape[0])
        return get_model(self.model_name, in_shape, out_shape, num_classes, **prm), num_classes

def get_factory(model_name="resnet18"):
    return ModelFactory(model_name)

factory = get_factory()

class ConvClassifier(nn.Module):
    def __init__(self, model, dropout, criterion, optimizer, lr_scheduler):
        super(ConvClassifier, self).__init__()
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.dropout = dropout
        
    def forward(self, x):
        return self.model(x)
    
    def train_step(self, images, labels):
        self.model.train()
        self.optimizer.zero_grad()
        outputs = self(images)
        loss = self.criterion(outputs, labels)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def validation_step(self, images, labels):
        self.model.eval()
        with torch.no_grad():
            outputs = self(images)
            _, predicted = torch.max(outputs.data, 1)
            total = labels.size(0)
            correct = (predicted == labels).sum().item()
        return correct / total

    def fit(self, train_loader, val_loader, epochs):
        best_acc = 0.0
        for epoch in range(epochs):
            running_loss = 0.0
            for i, data in enumerate(train_loader, 0):
                inputs, labels = data
                loss = self.train