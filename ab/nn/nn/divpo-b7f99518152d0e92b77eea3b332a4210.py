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
        self.object_block1 = Block(32,32)
        self._norm_layer(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1,bias=False)
        self.conv2 = nn.Sequential(self.conv2,nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.object_block2 = Block(64,64)
        self._norm_layer(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3,padding=1, bias=False)
        self.conv3 = nn.Sequential(self.conv3,nn.BatchNorm2d(128),nn.ReLU( inplace=True))
        self.object_block3= self._make_layer(128, 128, 2)
        self._norm_layer(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3,padding=1,bias=False)
        self.conv4 = nn.Sequential(self.conv4,nn.BatchNorm2d(256),nn.ReLU( inplace=True))
        self.object_block4 = self._make_layer(256,256,2)
        self._norm_layer(256)
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3,padding=1,bias=False)
        self.conv5 = nn.Sequential(self.conv5,nn.BatchNorm2d(512),nn.ReLU( inplace=True))
        self.object_block5= self._make_layer(512, 512,2)
        self._norm_layer(512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Initialize parameters of classification layer
        nn.init.normal_(self.classifier.weight, 0, 0.01)
        nn.init.constant_(self.classifier.bias, 0)

        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.to(self.device)

    def _norm_layer(self, num_channels):
        '''
        normalize layer
        '''
        return nn.BatchNorm2d(num_channels)

    def _make_layer(self, num_channels, out_channels,blocks):
        '''convolution residual block'''
        layers = []
        for _ in range(1,blocks + 1):
            layers.append(Block(num_channels,out_channels))
        return nn.Sequential(*layers)


    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.object_block1(x)
        x = self.conv2(x)
        x = self.object_block2(x)
        x = self.conv3(x)
        x = self.object_block3(x)
        x = self.conv4(x)
        x = self.object_block4(x)
        x = self.conv5(x)
        x = self.object_block5(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.conv1 = nn.Sequential(self.conv1,nn.BatchNorm2d(out_channels),nn.ReLU(inplace=True))
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Sequential(self.conv2,nn.BatchNorm2d(out_channels),nn.ReLU(inplace=True))
    def forward(self, x):
        return self.conv2(x)+x