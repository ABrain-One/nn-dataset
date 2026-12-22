import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        num_classes = int(out_shape[0])  # Number of target classes
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(32)
        
        # Two residual blocks
        self.block1 = ResidualBlock(32, 32, stride=1, prune_first=False)
        self.block2 = ResidualBlock(32, 64, stride=2, prune_first=True)
        self.block3 = ResidualBlock(64, 64, stride=1, prune_first=False)
        self.block4 = ResidualBlock(64, 128, stride=2, prune_first=True)
        self.block5 = ResidualBlock(128, 128, stride=1, prune_first=False)
        self.block6 = ResidualBlock(128, 128, stride=1, prune_first=False)
        self.block7 = ResidualBlock(128, 256, stride=2, prune_first=True)
        self.block8 = ResidualBlock(256, 256, stride=1, prune_first=False)
        self.block9 = ResidualBlock(256, 256, stride=1, prune_first=False)
        self.block10 = ResidualBlock(256, 256, stride=1, prune_first=False)
        self.block11 = ResidualBlock(256, 512, stride=2, prune_first=True)
        self.block12 = ResidualBlock(512, 512, stride=1, prune_first=False)
        self.block13 = ResidualBlock(512, 512, stride=1, prune_first=False)
        
        # Global average pooling and classifier
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        
        # Move to device and create optimizer/criterion
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.bn(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)
        x = self.block13(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, prune_first):
        super().__init__()
        self.prune_first = prune_first
        
        # First convolutional layer
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # Second convolutional layer
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Identity mapping
        if in_channels != out_channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Identity()
    
    def forward(self, x):
        identity = x
        
        # First convolution
        out = self.conv1(x)
        out = self.relu(out)
        out = self.bn1(out)
        
        # Second convolution
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Add identity and apply ReLU
        if self.prune_first:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        
        return out