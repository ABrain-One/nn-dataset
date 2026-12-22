import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride=1, use_projection=False):
        super().__init__()
        self.use_projection = use_projection
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        
        if use_projection:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.groups = 1
        self.width_per_group = 64 // self.groups
        self.mid_channels = self.width_per_group * 4
        
        self.stem = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = nn.Sequential(
            BottleneckBlock(64, self.mid_channels, 256, stride=1, use_projection=True),
            BottleneckBlock(256, self.mid_channels, 256),
            BottleneckBlock(256, self.mid_channels, 256)
        )
        
        self.layer2 = nn.Sequential(
            BottleneckBlock(256, self.mid_channels * 2, 512, stride=2, use_projection=True),
            BottleneckBlock(512, self.mid_channels * 2, 512),
            BottleneckBlock(512, self.mid_channels * 2, 512),
            BottleneckBlock(512, self.mid_channels * 2, 512)
        )
        
        self.layer3 = nn.Sequential(
            BottleneckBlock(512, self.mid_channels * 4, 1024, stride=2, use_projection=True),
            BottleneckBlock(1024, self.mid_channels * 4, 1024),
            BottleneckBlock(1024, self.mid_channels * 4, 1024),
            BottleneckBlock(1024, self.mid_channels * 4, 1024),
            BottleneckBlock(1024, self.mid_channels * 4, 1024),
            BottleneckBlock(1024, self.mid_channels * 4, 1024),
            BottleneckBlock(1024, self.mid_channels * 4, 1024),
            BottleneckBlock(1024, self.mid_channels * 4, 1024)
        )
        
        self.layer4 = nn.Sequential(
            BottleneckBlock(1024, self.mid_channels * 8, 2048, stride=2, use_projection=True),
            BottleneckBlock(2048, self.mid_channels * 8, 2048),
            BottleneckBlock(2048, self.mid_channels * 8, 2048)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(2048, self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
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