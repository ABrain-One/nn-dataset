import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4, groups=1, width_per_group=64):
        super().__init__()
        width = int(out_channels * (width_per_group / 64)) * groups
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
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
        self.groups = 8
        self.width_per_group = 64 // self.groups
        self.in_channels = in_shape[1]
        self.out_channels = 64
        self.stride = 1
        
        self.conv1 = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = nn.Sequential(
            BottleneckBlock(self.out_channels, 64, stride=self.stride, groups=self.groups, width_per_group=self.width_per_group),
            BottleneckBlock(64, 64, groups=self.groups, width_per_group=self.width_per_group)
        )
        self.stride = 2
        self.layer2 = nn.Sequential(
            BottleneckBlock(64, 128, stride=self.stride, groups=self.groups, width_per_group=self.width_per_group),
            BottleneckBlock(128, 128, groups=self.groups, width_per_group=self.width_per_group),
            BottleneckBlock(128, 128, groups=self.groups, width_per_group=self.width_per_group)
        )
        self.stride = 2
        self.layer3 = nn.Sequential(
            BottleneckBlock(128, 256, stride=self.stride, groups=self.groups, width_per_group=self.width_per_group),
            BottleneckBlock(256, 256, groups=self.groups, width_per_group=self.width_per_group),
            BottleneckBlock(256, 256, groups=self.groups, width_per_group=self.width_per_group),
            BottleneckBlock(256, 256, groups=self.groups, width_per_group=self.width_per_group)
        )
        self.stride = 2
        self.layer4 = nn.Sequential(
            BottleneckBlock(256, 512, stride=self.stride, groups=self.groups, width_per_group=self.width_per_group),
            BottleneckBlock(512, 512, groups=self.groups, width_per_group=self.width_per_group)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, int(out_shape[0]))
    
    def forward(self, x):
        x = self.conv1(x)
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