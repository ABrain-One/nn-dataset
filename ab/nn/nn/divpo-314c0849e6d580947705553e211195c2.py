import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        mid_channels = in_channels * expand_ratio
        layers = []
        
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(mid_channels))
            layers.append(nn.ReLU(inplace=True))
        
        layers += [
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ]
        
        self.layers = nn.Sequential(*layers)
        self.shortcut = nn.Identity()
        
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        out = self.layers(x)
        out += self.shortcut(identity)
        out = nn.functional.relu(out, inplace=True)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.stem = nn.Conv2d(self.in_channels, 16, kernel_size=3, stride=1, padding=1)
        self.blocks = nn.Sequential(
            Block(16, 16, stride=1, expand_ratio=1),
            Block(16, 24, stride=2, expand_ratio=4),
            Block(24, 24, stride=1, expand_ratio=4),
            Block(24, 40, stride=2, expand_ratio=4),
            Block(40, 40, stride=1, expand_ratio=4),
            Block(40, 80, stride=2, expand_ratio=4),
            Block(80, 80, stride=1, expand_ratio=4),
            Block(80, 80, stride=1, expand_ratio=4),
            Block(80, 80, stride=1, expand_ratio=4),
            Block(80, 96, stride=1, expand_ratio=4),
            Block(96, 96, stride=1, expand_ratio=4),
            Block(96, 112, stride=1, expand_ratio=4),
            Block(112, 112, stride=1, expand_ratio=4),
            Block(112, 192, stride=2, expand_ratio=6),
            Block(192, 192, stride=1, expand_ratio=6),
            Block(192, 192, stride=1, expand_ratio=6),
            Block(192, 320, stride=1, expand_ratio=6)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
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