import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_in_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = get_in_channels(in_shape)
        self.num_classes = out_shape[0]
        
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        self.to(device)
        
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def forward(self, x):
        x = self.features(x)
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

    def __repr__(self):
        return f"{self.__class__.__name__}(lr={self.lr}, momentum={self.momentum})"



def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}


def supported_hyperparameters():
    return {'lr', 'momentum'}