import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise Separable Convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        
        # First convolutional layer
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        
        # Depthwise separable convolutions with residual connections
        self.bneck1 = self._make_bottleneck(32, 64, 1, 2, 1)
        self.bneck2 = self._make_bottleneck(64, 128, 2, 2, 1)
        self.bneck3 = self._make_bottleneck(128, 256, 2, 2, 1)
        self.bneck4 = self._make_bottleneck(256, 512, 1, 2, 1)
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
    
    def _make_bottleneck(self, in_channels, out_channels, depth, stride, expand_ratio):
        layers = []
        layers.append(DepthwiseSeparableConv(in_channels, in_channels * expand_ratio, kernel_size=3, stride=stride, padding=1))
        layers.append(nn.BatchNorm2d(in_channels * expand_ratio))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        for _ in range(1, depth):
            layers.append(nn.ReLU(inplace=True))
            layers.append(DepthwiseSeparableConv(out_channels, out_channels * expand_ratio, kernel_size=3, stride=1, padding=1))
            layers.append(nn.BatchNorm2d(out_channels * expand_ratio))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(out_channels * expand_ratio, out_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.bneck1(x)
        x = self.bneck2(x)
        x = self.bneck3(x)
        x = self.bneck4(x)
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