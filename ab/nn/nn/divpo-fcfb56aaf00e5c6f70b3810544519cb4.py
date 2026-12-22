import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise separable convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=stride, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        
        # Extracting input dimensions
        self.in_channels = in_shape[1]
        self.height = in_shape[2]
        self.width = in_shape[3]
        
        # First convolutional layer with a reduced output size
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU()
        self.norm = nn.BatchNorm2d(32)
        
        # Depthwise separable convolution blocks
        self.bneck1 = self._build_bottleneck(32, 64, stride=2, repeats=1)
        self.bneck2 = self._build_bottleneck(64, 128, stride=2, repeats=1)
        self.bneck3 = self._build_bottleneck(128, 256, stride=2, repeats=2)
        self.bneck4 = self._build_bottleneck(256, 512, stride=2, repeats=3)
        
        # Last convolution before pooling
        self.last_conv = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1)
        self.relu_last = nn.ReLU()
        self.norm_last = nn.BatchNorm2d(1024)
        
        # Global average pooling and classifier
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, self.num_classes)
    
    def _build_bottleneck(self, in_channels, out_channels, stride, repeats):
        layers = []
        layers.append(DepthwiseSeparableConv(in_channels, out_channels, stride=stride))
        layers.append(nn.ReLU())
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.Dropout(0.2))  # Adding dropout for regularization
        
        for _ in range(1, repeats):
            layers.append(DepthwiseSeparableConv(out_channels, out_channels, stride=1))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.Dropout(0.2))  # Adding dropout for regularization
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.norm(x)
        
        x = self.bneck1(x)
        x = self.bneck2(x)
        x = self.bneck3(x)
        x = self.bneck4(x)
        
        x = self.last_conv(x)
        x = self.relu_last(x)
        x = self.norm_last(x)
        
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()