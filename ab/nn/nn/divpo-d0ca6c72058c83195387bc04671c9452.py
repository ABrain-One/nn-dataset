import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = Block(32, 32)
        self.block2 = Block(32, 64)
        self.block3 = Block(64, 128)
        self.block4 = Block(128, 256)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        return self.block(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr'] = prm.get('lr', 0.01)
    kwargs['momentum'] = prm.get('momentum', 0.9)
    return kwargs

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    kwargs['lr']