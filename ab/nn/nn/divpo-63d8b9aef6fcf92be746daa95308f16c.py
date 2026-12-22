import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1,bias=False)
        self.conv1 = nn.Sequential(self.conv1,nn.BatchNorm2d(32),nn.ReLU(True))
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2,padding=0,dilation=1)
        self.object_block_1 = Block(32,32)
        self.object_block_2 = Block(32,32)
        self.avg1 = nn.AvgPool2d(2)
        self.avgavg = nn.AdaptiveAvgPool2d((7,7))
        self._feature_size = 32
        self._global_feature_size = 7*7*32
        self.classifier = nn.Linear(self._global_feature_size, out_shape[0])


        in_channels = int(in_shape[0])   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        # self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        # ... rest of the feature extractor ...
        # self.classifier = nn.Linear(64, num_classes)
        # Use prm.get('dropout', 0.0) or prm.get('weight_decay', 0.0) ONLY if you also list them in supported_hyperparameters

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.object_block_1(x)
        x = self.object_block_2(x)
        x=self.avg1(x)
        x=self.avgavg(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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
            torch.nn.utils.clip_grad_norm_(self.parameters(),3)
            self.optimizer.step()
            
        
        

class Block(nn.Module):
    def __init__(self, in_channels,channels):
        super(Block, self).__init__()
        layers = []
        layers += [
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)]
        layers += [
            nn.Conv2d( channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)]

        self.listnet = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.listnet(x)