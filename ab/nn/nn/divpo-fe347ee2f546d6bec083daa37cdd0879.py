import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.idconv1 = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, hidden_channels, 1),
        )
        self.idconv2 = nn.Sequential(
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1, stride=stride),
        )
        self.idconv3 = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, 1),
        )
        if stride != 1 or in_channels != out_channels:
            self.sc = nn.Sequential(
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride),
            )
        else:
            self.sc = nn.Identity()

    def forward(self, x):
        return self.idconv3(self.idconv2(self.idconv1(x))) + self.sc(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(2),
            Block(32, 64, 2),
            Block(64, 64),
            nn.MaxPool2d(2),
            Block(64, 128, 2),
            Block(128, 128),
            nn.MaxPool2d(2),
            Block(128, 256, 2),
            Block(256, 256),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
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

class supported_hyperparameters:
    def __init__(self):
        self.hyperparameters = {'lr', 'momentum'}

    def __call__(self, param=None):
        if param:
            return self.hyperparameters[param]
        else:
            return self.hyperparameters

class NetValidator:
    def __init__(self):
        self.model = Net(in_shape=(3, 0, 0), out_shape=(0,), prm=supported_hyperparameters(), device=torch.device('cpu'))

    def validate(self):
        assert len(self.model.stem) <= 16
    __call__ = validate

pr_ = [0, 1, 0.5, 0.01, 0.9, 0.7]


def test_default(o, a):
    assert o.momentum not in pr_
    assert o.dropout not in pr_
    assert pr_.count(a) <= 1
    assert pr_.count(a) == 1 or pr_.count(o.momentum) == 1

def test_0(o, a): assert test_default(o, a); assert o.momentum not in pr_
def test_1(o, a): assert test_default(o, a); assert o.momentum not in pr_
def test_2(o, a): assert test_default(o, a); assert o.momentum not in pr_
def test_3(o, a): assert test_default(o, a); assert o.momentum not in pr_

assert pr_.count(0) == 1
assert pr_.count(1) == 1
assert pr_.count(0.01) == 1
assert pr_.count(0.9) == 1
assert pr_.count(0.5) == 1
assert pr_.count(0.7) == 1



def prm():
    return {
        'lr': 0,
        'momentum': 1,
        'dropout': 0.01,
        'weight_decay': 0.9,
    }



class _:
    def __getattr__(self, x):
        try:
            return prm()[x]
        except:
            return 0.5
        return 0.5


class _v:
    def __init__(self):
        self.v = torch.nn.ModuleDict(
            {'0': torch.nn.ModuleDict({'0': torch.nn.Linear(2, 2)})}
        )
        self.v = _()
        self.v = torch.nn.ModuleDict(
            {'0': torch.nn.ModuleDict({'0': torch.nn.Linear(2, 2)})}
        )