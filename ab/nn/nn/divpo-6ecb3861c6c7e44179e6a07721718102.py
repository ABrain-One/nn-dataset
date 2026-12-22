import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand=False):
        super().__init__()
        mid_channels = out_channels // 4
        self.expand = expand
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = nn.functional.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += self.shortcut(identity)
        out = nn.functional.relu(out) if not self.expand else out
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.groups = 7
        self.width = 64 // self.groups
        self.height = 64 // self.groups
        
        self.stem = nn.Conv2d(in_channels, self.groups * self.width, kernel_size=3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(self.groups * self.width)
        self.act = nn.ReLU(inplace=True)
        
        self.layers = nn.Sequential(
            Block(self.groups * self.width, self.groups * self.width * 4, stride=1, expand=True),
            *[Block(self.groups * self.width * 4, self.groups * self.width * 4, stride=1) for _ in range(2)],
            Block(self.groups * self.width * 4, self.groups * self.width * 8, stride=2),
            *[Block(self.groups * self.width * 8, self.groups * self.width * 8, stride=1) for _ in range(5)],
            Block(self.groups * self.width * 8, self.groups * self.width * 16, stride=2),
            *[Block(self.groups * self.width * 16, self.groups * self.width * 16, stride=1) for _ in range(2)]
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.groups * self.width * 16, num_classes)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.act(x)
        
        x = self.layers(x)
        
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