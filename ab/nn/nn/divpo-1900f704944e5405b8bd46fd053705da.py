import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = Block(128, 128)
        self.block2 = Block(128, 256, kernel_size=3, stride=1, padding=1)
        self.block3 = Block(256, 256)
        self.block4 = Block(256, 512, kernel_size=3, stride=1, padding=1)
        self.block5 = Block(512, 512)
        self.block6 = Block(512, 1024, kernel_size=3, stride=1, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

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

def prm_range(prm, key, start, stop, step):
    values = []
    for i in range(start, stop, step):
        values.append(prm.copy())
        values[-1][key] = i
    return values

def merge_dicts(a, b):
    for k, v in b.items():
        if k in a:
            if isinstance(v, dict) and isinstance(a[k], dict):
                merge_dicts(a[k], v)
            elif isinstance(v, list) and isinstance(a[k], list):
                a[k] += v
            else:
                a[k] = v
        else:
            a[k] = v

def merge_prms(*prms):
    prm = {}
    for p in prms:
        merge_dicts(prm, p)
    return prm

def generate_hyperparameters(default_prm, learning_rates, momentums, weight_decays):
    prms = []
    for lr in learning_rates:
        for momentum in momentums:
            for weight_decay in weight_decays:
                new_prm = merge_prms(default_prm, {'lr': lr, 'momentum': momentum})
                if weight_decay is not None:
                    new_prm = merge_prms(new_prm, {'weight_decay': weight_decay})
                prms.append(new_prm)
    return prms

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(self, prm):
    self.to(self.device)
    self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
        loss = self.criteria[0](outputs, labels)
        loss.backward()
        self.optimizer.step()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(self, prm):
    self.to(self.device)
    self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
        loss = self.criteria[0](outputs, labels)
        loss.backward()
        self.optimizer.step()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(self, prm):
    self.to(self.device)
    self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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