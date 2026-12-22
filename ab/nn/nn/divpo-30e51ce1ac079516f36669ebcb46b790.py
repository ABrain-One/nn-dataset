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
        
        # If we use expansion in the middle, add a 1x1 convolution layer
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(mid_channels))
            layers.append(nn.ReLU(inplace=True))
        
        # Add 3x3 convolution layer
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(mid_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # Add 1x1 convolution layer to map to out_channels
        layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        out = self.layers(x)
        if self.use_res_connect:
            out += identity
        return nn.functional.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # Derive input channels from in_shape[1]
        num_classes = int(out_shape[0])  # Number of target classes
        stem_channels = 32
        
        # First convolutional layer to reduce spatial dimensions and increase channel count
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(stem_channels)
        self.stem_relu = nn.ReLU(inplace=True)
        self.stem_pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        
        # A block group with two similar blocks
        self.group1 = Block(stem_channels, 16, stride=1, expand_ratio=1)
        self.group2 = Block(16, 32, stride=2, expand_ratio=6)
        
        # A block group with four similar blocks
        self.group3 = Block(32, 64, stride=2, expand_ratio=6)
        for _ in range(2):
            self.group3 = nn.Sequential(self.group3, Block(64, 64, stride=1, expand_ratio=6))
        
        # A block group with two similar blocks
        self.group4 = Block(64, 96, stride=2, expand_ratio=6)
        self.group5 = Block(96, 128, stride=1, expand_ratio=6)
        
        # Another block group with two similar blocks
        self.group6 = Block(128, 128, stride=1, expand_ratio=6)
        self.group7 = Block(128, 192, stride=2, expand_ratio=6)
        for _ in range(1):
            self.group7 = nn.Sequential(self.group7, Block(192, 192, stride=1, expand_ratio=6))
        
        # A block group with one similar block
        self.group8 = Block(192, 320, stride=1, expand_ratio=6)
        
        # Linear projection layer to map to the number of classes
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, num_classes)
        
        # Use learning rate and momentum from the hyperparameters
        self.lr = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem_relu(self.stem_bn(self.stem(x)))
        x = self.stem_pool(x)
        x = self.group1(x)
        x = self.group2(x)
        x = self.group3(x)
        x = self.group4(x)
        x = self.group5(x)
        x = self.group6(x)
        x = self.group7(x)
        x = self.group8(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)  # Gradient clipping
            self.optimizer.step()