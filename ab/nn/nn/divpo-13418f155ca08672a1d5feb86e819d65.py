import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Bottleneck residual block
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expansion = expansion
        self.compress_channels = out_channels // self.expansion
        
        # First 1x1 convolution to reduce dimensionality
        self.conv1 = nn.Conv2d(in_channels, self.compress_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.compress_channels)
        
        # Second 3x3 convolution
        self.conv2 = nn.Conv2d(self.compress_channels, self.compress_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.compress_channels)
        
        # Third 1x1 convolution to increase dimensionality back
        self.conv3 = nn.Conv2d(self.compress_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Identity mapping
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
        out = nn.functional.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Stack of residual blocks
        self.layers = nn.Sequential(
            Bottleneck(64, 64, stride=1),          # Output: 64x16x16
            Bottleneck(64, 128, stride=2),         # Output: 128x8x8
            Bottleneck(128, 256, stride=2),        # Output: 256x4x4
            Bottleneck(256, 512, stride=2),        # Output: 512x2x2
            Bottleneck(512, 512, stride=1)         # Output: 512x1x1
        )
        
        # Classifier
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layers(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))  # Output: NxCx1x1
        x = x.view(x.size(0), -1)                        # Output: Nx512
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