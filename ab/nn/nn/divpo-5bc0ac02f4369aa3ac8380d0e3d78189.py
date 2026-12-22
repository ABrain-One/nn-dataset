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
        
        # Expand phase (using depthwise convolution)
        if expand_ratio > 1:
            layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(mid_channels))
            layers.append(nn.ReLU(inplace=True))
        
        # Depthwise convolution
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False))
        layers.append(nn.BatchNorm2d(mid_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # Contract phase (using 1x1 convolution)
        layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x):
        identity = x
        out = self.layers(x)
        if self.use_res_connect:
            out += identity
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Deriving input channels
        num_classes = int(out_shape[0])  # Number of target classes
        strides = [1, 2, 2, 2]
        channels = [64, 128, 256, 512, 1024]
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=strides[0], padding=1)
        self.stem_bn = nn.BatchNorm2d(channels[0])
        self.stem_relu = nn.ReLU(inplace=True)
        
        # A series of residual blocks
        self.blocks = nn.Sequential(
            Block(channels[0], channels[1], stride=strides[1]),  # First block must have stride
            Block(channels[1], channels[1]),
            Block(channels[1], channels[2], stride=strides[2]),
            Block(channels[2], channels[2]),
            Block(channels[2], channels[3], stride=strides[3]),
            Block(channels[3], channels[3])
        )
        
        # Pooling and prediction layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(channels[3], num_classes)

    def forward(self, x):
        x = self.stem_relu(self.stem_bn(self.stem(x)))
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