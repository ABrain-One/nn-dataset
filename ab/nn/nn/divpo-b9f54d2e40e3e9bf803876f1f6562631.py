import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bottleneck block 1
        self.bottleneck1 = self._make_bottleneck_block(32, 32, kernel_size=3, stride=1, padding=1, n=2)
        
        # Transition block 1
        self.transition1 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        
        # Bottleneck block 2
        self.bottleneck2 = self._make_bottleneck_block(64, 64, kernel_size=3, stride=1, padding=1, n=2)
        
        # Transition block 2
        self.transition2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        
        # Bottleneck block 3
        self.bottleneck3 = self._make_bottleneck_block(128, 128, kernel_size=3, stride=1, padding=1, n=2)
        
        # Transition block 3
        self.transition3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        
        # Bottleneck block 4
        self.bottleneck4 = self._make_bottleneck_block(256, 256, kernel_size=3, stride=1, padding=1, n=2)
        
        # Average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Linear(256, num_classes)
    
    def _make_bottleneck_block(self, in_channels, out_channels, kernel_size, stride, padding, n):
        layers = []
        for i in range(n):
            if i == 0:
                layers.append(BottleneckLayer(in_channels, out_channels, kernel_size, stride, padding))
            else:
                layers.append(BottleneckLayer(out_channels, out_channels, kernel_size, 1, padding))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.bottleneck1(x)
        x = self.transition1(x)
        
        x = self.bottleneck2(x)
        x = self.transition2(x)
        
        x = self.bottleneck3(x)
        x = self.transition3(x)
        
        x = self.bottleneck4(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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

class BottleneckLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1)
        self.conv2 = nn.Conv2d(out_channels // 4, out_channels // 4, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv3 = nn.Conv2d(out_channels // 4, out_channels, kernel_size=1)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(out_channels // 4)
        self.bn2 = nn.BatchNorm2d(out_channels // 4)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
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