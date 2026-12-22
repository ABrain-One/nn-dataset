import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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


def supported_hyperparameters():
    return {'lr', 'momentum'}


def prm_keys(in_shape, out_shape, prm):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)
    return set(net.supported_hyperparameters())


def train_setup(net, prm):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    net.train_setup(prm)
    net.to(device)


def learn(net, train_data):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    net.train()
    for inputs, labels in train_data:
        inputs = inputs.to(device)
        labels = labels.to(device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        net.optimizer.step()


def supported_hyperparameters():
    return {'lr', 'momentum'}


def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model


def train_setup(model, prm):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model.train_setup(prm)
    model.to(device)


def learn(model, train_data):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model.train()
    for inputs, labels in train_data:
        inputs = inputs.to(device)
        labels = labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        model.optimizer.step()