import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, use_bn=True):
        super(Block, self).__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=(not use_bn))]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1)
        self.layer2 = Block(32, 64, kernel_size=3, padding=1, stride=2)
        self.layer3 = nn.Sequential(
            Block(64, 64, kernel_size=3, padding=1, stride=1),
            Block(64, 128, kernel_size=3, padding=1, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(128, 128, kernel_size=3, padding=1, stride=1),
            Block(128, 256, kernel_size=3, padding=1, stride=2)
        )
        self.layer5 = nn.Sequential(
            Block(256, 256, kernel_size=3, padding=1, stride=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        
        self._set_training_mode(prm.get('mode', 'train'))
    
    def _set_training_mode(self, mode):
        self.train_mode = mode == 'train'
    
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self._set_training_mode(prm.get('mode', 'train'))
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
    
    def learn(self, train_data):
        if not self.train_mode:
            raise RuntimeError("Model is not in training mode")
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __repr__(self):
        return super().__repr__() + f'(stem={self.stem}, layer1={self.layer1}, layer2={self.layer2}, layer3={self.layer3}, layer4={self.layer4}, layer5={self.layer5}, classifier={self.classifier})'

def supported_hyperparameters():
    return {'lr', 'momentum'}