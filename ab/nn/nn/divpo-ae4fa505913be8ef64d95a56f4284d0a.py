import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1,bias=False)
        self.conv1 = nn.Sequential(self.conv1,nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2,padding=0,dilation=1)
        self.object1=self.build_block(32,32,3,1,pooling=False)
        self.object2=self.build_block(32,64,3,1,pooling=True)
        self.object3=self.build_block(64,256,3,2,pooling=False)
        self.object4=self.build_block(256,512,3,2,pooling=False)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self._network_initialization(ou_shape=out_shape[0])
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        
    def build_block(self, in_channels, out_channels,kernel_size,stride,pooling):
        layers = []
        if pooling==True:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,stride=stride,padding=1,bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2,padding=0,dilation=1))
        else:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,stride=stride,padding=1,bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        self.in_channels = out_channels
        return nn.Sequential(*layers)
        
    
    def _network_initialization(self, ou_shape):
        self.fc = nn.Linear(512 * 6 * 6, ou_shape)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.object1(x)
        x = self.object2(x)
        x = self.object3(x)
        x = self.object4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0),-1)
        x = self.fc(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()