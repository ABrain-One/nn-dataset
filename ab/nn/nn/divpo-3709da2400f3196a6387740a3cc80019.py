import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64, 64),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.layer1 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128)
        )

        self.layer2 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )

        self.layer3 = nn.Sequential(
            Block(256, 512, stride=2),
            Block(512, 512)
        )

        self.layer4 = nn.Sequential(
            Block(512, 512, stride=2),
            Block(512, 512)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return "EdgeFriendlyNet"


def check_trace(m):
    if isinstance(m, nn.ReLU) or isinstance(m, nn.MaxPool2d):
        assert m.inplace
    if isinstance(m, nn.Conv2d):
        assert m.padding == (1, 1)
        assert m.stride == (2, 2)
        assert m.dilation == (1, 1)
        assert m.groups == 1
    assert len(list(m.children())) == 0

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_prm(prm):
    for k in prm:
        assert k in {'lr', 'momentum'}

def get_eps():
    return {
        'lr': 0.001,
        'momentum': 0.9
    }

def calc_eps(prm):
    validate_prm(prm)
    eps = get_eps()
    return {k: eps[k] * prm.get(k, 1) for k in eps}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_prm(prm):
    for k in prm:
        assert k in {'lr', 'momentum'}

def get_eps():
    return {
        'lr': 0.001,
        'momentum': 0.9
    }

def calc_eps(prm):
    validate_prm(prm)
    eps = get_eps()
    return {k: eps[k] * prm.get(k, 1) for k in eps}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_prm(prm):
    for k in prm:
        assert k in {'lr', 'momentum'}

def get_eps():
    return {
        'lr': 0.001,
        'momentum': 0.9
    }

def calc_eps(prm):
    validate_prm(prm)
    eps = get_eps()
    return {k: eps[k] * prm.get(k, 1) for k in eps}

def check_trace(m):
    if isinstance(m, nn.ReLU) or isinstance(m, nn.MaxPool2d):
        assert m.inplace
    if isinstance(m, nn.Conv2d):
        assert m.padding == (1, 1)
        assert m.stride == (2, 2)
        assert m.dilation == (1, 1)
        assert m.groups == 1
    assert len(list(m.children())) == 0

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_prm(prm):
    for k in prm:
        assert k in {'lr', 'momentum'}

def get_eps():
    return {
        'lr': 0.001,
        'momentum': 0.9
    }

def calc_eps(prm):
    validate_prm(prm)
    eps = get_eps()
    return {k: eps[k] * prm.get(k, 1) for k in eps}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_prm(prm):
    for k in prm:
        assert k in {'lr', 'momentum'}

def get_eps():
    return {
        'lr': 0.001,
        'momentum': 0.9
    }

def calc_eps(prm):
    validate_prm(prm)
    eps = get_eps()
    return {k: eps[k] * prm.get(k, 1) for k in eps}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_prm(prm):
    for k in prm:
        assert k in {'lr', 'momentum'}