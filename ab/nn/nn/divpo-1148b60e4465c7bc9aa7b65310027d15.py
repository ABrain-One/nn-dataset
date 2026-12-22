import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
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
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.blocks = nn.Sequential(
            Block(64, 64),
            Block(64, 64),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128),
            Block(128, 128),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256),
            Block(256, 256),
            Block(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512),
            Block(512, 512),
            Block(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(512, num_classes)
        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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

def train_setup(model, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def learn(model, train_data):
    model.learn(train_data)
    return model

def check_hyperparameters(prm):
    supported = {'lr', 'momentum'}
    for hp in prm:
        assert hp in supported, hp

def get_train_setup(prm):
    check_hyperparameters(prm)
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    return train_setup(model, prm)

def prm_to_args(prm):
    return {
        'lr': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9),
        'in_shape': (3, 32, 32),
        'out_shape': (10,),
        'device': torch.device('cpu')
    }

def get_model():
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'in_shape': (3, 32, 32),
        'out_shape': (10,),
        'device': torch.device('cpu')
    }
    return Net(**prm_to_args(prm))

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def learn(model, train_data):
    model.learn(train_data)
    return model

def check_hyperparameters(prm):
    supported = {'lr', 'momentum'}
    for hp in prm:
        assert hp in supported, hp

def get_train_setup(prm):
    check_hyperparameters(prm)
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    return train_setup(model, prm)

def prm_to_args(prm):
    return {
        'lr': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9),
        'in_shape': (3, 32, 32),
        'out_shape': (10,),
        'device': torch.device('cpu')
    }

def get_model():
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'in_shape': (3, 32, 32),
        'out_shape': (10,),
        'device': torch.device('cpu')
    }
    return Net(**prm_to_args(prm))

def check_hyperparameters(prm):
    supported = {'lr', 'momentum'}
    for hp in prm:
        assert hp in supported, hp

def get_train_setup(prm):
    check_hyperparameters(prm)
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    return train_setup(model, prm)

def prm_to_args(prm):
    return {
        'lr': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9),
        'in_shape': (3, 32, 32),
        'out_shape': (10,),
        'device': torch.device('cpu')
    }

def get_model():
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'in_shape': (3, 32, 32),
        'out_shape': (10,),
        'device': torch.device('cpu')
    }
    return Net(**prm_to_args(prm))

def check_hyperparameters(prm):
    supported = {'lr', 'momentum'}
    for hp in prm:
        assert hp in supported, hp