import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expansion = expansion
        self.conv1 = nn.Conv2d(in_channels, out_channels // expansion, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels // expansion)
        self.conv2 = nn.Conv2d(out_channels // expansion, out_channels // expansion, kernel_size=3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels // expansion)
        self.conv3 = nn.Conv2d(out_channels // expansion, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        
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
        self.num_classes = int(out_shape[0])
        self.in_channels = in_shape[1]
        self.base_channels = 64
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self._create_layers()

    def _create_layers(self):
        self.conv_stem = nn.Conv2d(self.in_channels, self.base_channels, kernel_size=7, stride=2, padding=3)
        self.bn_stem = nn.BatchNorm2d(self.base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = nn.Sequential(
            BottleneckBlock(self.base_channels, self.base_channels * 4, stride=1),
            BottleneckBlock(self.base_channels * 4, self.base_channels * 4),
            BottleneckBlock(self.base_channels * 4, self.base_channels * 4)
        )
        
        self.layer2 = nn.Sequential(
            BottleneckBlock(self.base_channels * 4, self.base_channels * 8, stride=2),
            BottleneckBlock(self.base_channels * 8, self.base_channels * 8),
            BottleneckBlock(self.base_channels * 8, self.base_channels * 8),
            BottleneckBlock(self.base_channels * 8, self.base_channels * 8)
        )
        
        self.layer3 = nn.Sequential(
            BottleneckBlock(self.base_channels * 8, self.base_channels * 16, stride=2),
            BottleneckBlock(self.base_channels * 16, self.base_channels * 16),
            BottleneckBlock(self.base_channels * 16, self.base_channels * 16),
            BottleneckBlock(self.base_channels * 16, self.base_channels * 16),
        )
        
        self.layer4 = nn.Sequential(
            BottleneckBlock(self.base_channels * 16, self.base_channels * 32, stride=2),
            BottleneckBlock(self.base_channels * 32, self.base_channels * 32)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.base_channels * 32, self.num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.relu(x)
        x = self.max_pool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=self.learning_rate, 
            momentum=self.momentum,
        )

    def learn(self, train_data):
        self.train()
        for batch_idx, (inputs, targets) in enumerate(train_data):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()