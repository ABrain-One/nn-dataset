import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expansion = expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        
        self.in_channels = in_channels
        self.out_channels = 64
        self.mid_channels = 64 // 4
        self.stride = 1
        
        self.first_conv = nn.Conv2d(in_channels, self.out_channels, kernel_size=7, stride=2, padding=3)
        self.bn = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = nn.Sequential(
            BottleneckBlock(self.out_channels, self.mid_channels, self.out_channels * 4, stride=self.stride),
            BottleneckBlock(self.out_channels * 4, self.mid_channels, self.out_channels * 4)
        )
        
        self.stride = 2
        self.mid_channels *= 2
        self.layer2 = nn.Sequential(
            BottleneckBlock(self.out_channels * 4, self.mid_channels, self.out_channels * 8, stride=self.stride),
            BottleneckBlock(self.out_channels * 8, self.mid_channels, self.out_channels * 8),
            BottleneckBlock(self.out_channels * 8, self.mid_channels, self.out_channels * 8)
        )
        
        self.stride = 2
        self.mid_channels *= 2
        self.layer3 = nn.Sequential(
            BottleneckBlock(self.out_channels * 8, self.mid_channels, self.out_channels * 16, stride=self.stride),
            BottleneckBlock(self.out_channels * 16, self.mid_channels, self.out_channels * 16),
            BottleneckBlock(self.out_channels * 16, self.mid_channels, self.out_channels * 16),
            BottleneckBlock(self.out_channels * 16, self.mid_channels, self.out_channels * 16)
        )
        
        self.stride = 2
        self.mid_channels *= 2
        self.layer4 = nn.Sequential(
            BottleneckBlock(self.out_channels * 16, self.mid_channels, self.out_channels * 32, stride=self.stride),
            BottleneckBlock(self.out_channels * 32, self.mid_channels, self.out_channels * 32)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.out_channels * 32, num_classes)
        
        self.train_setup(prm)

    def forward(self, x):
        x = self.first_conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.max_pool(x)
        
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