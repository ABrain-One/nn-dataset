import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        mid_channels = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        layers = []
        
        # Expand channel
        if expand_ratio > 1:
            layers += [
                nn.Conv2d(in_channels, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True)
            ]
        
        # Depthwise convolution
        layers += [
            nn.Conv2d(mid_channels, mid_channels, 3, stride, 1, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        ]
        
        # Shrink channel
        layers += [
            nn.Conv2d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        ]
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        identity = x
        
        out = self.conv(x)
        if self.use_res_connect:
            out += identity
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels correctly
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        
        self.layers = nn.Sequential(
            Block(32, 16, stride=1, expand_ratio=1),  # No downsample
            nn.Sequential(
                Block(16, 24, stride=2, expand_ratio=4),
                Block(24, 24, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(24, 40, stride=2, expand_ratio=4),
                Block(40, 40, stride=1, expand_ratio=4),
                Block(40, 40, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(40, 80, stride=2, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(80, 96, stride=1, expand_ratio=6),  # No downsample
                Block(96, 96, stride=1, expand_ratio=6)
            )
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(96, num_classes)
        self.relu = nn.ReLU(inplace=True)
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.bn(x)
        x = self.maxpool(x)
        x = self.layers(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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