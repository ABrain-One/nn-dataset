import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        mid_channels = out_channels // expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        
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
        self.num_blocks = [2, 2, 2, 2]
        self.block_size = 32
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # 3 for CIFAR-10
        self.out_channels = 64
        self.num_classes = int(out_shape[0])
        self.kernel_size = 7
        self.stride = 2
        self.padding = 3
        
        self.conv_stem = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)
        self.bn_stem = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.layer1 = nn.Sequential(
            BottleneckBlock(self.out_channels, 64, stride=1),
            BottleneckBlock(64, 64)
        )
        
        self.layer2 = nn.Sequential(
            BottleneckBlock(64, 128, stride=2),
            BottleneckBlock(128, 128),
            BottleneckBlock(128, 128)
        )
        
        self.layer3 = nn.Sequential(
            BottleneckBlock(128, 256, stride=2),
            BottleneckBlock(256, 256),
            BottleneckBlock(256, 256),
            BottleneckBlock(256, 256)
        )
        
        self.layer4 = nn.Sequential(
            BottleneckBlock(256, 512, stride=2),
            BottleneckBlock(512, 512),
            BottleneckBlock(512, 512)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
        self.relu = nn.ReLU(inplace=True)
        
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.relu(x)
        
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