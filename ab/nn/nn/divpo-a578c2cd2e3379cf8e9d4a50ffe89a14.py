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
        
        # Add a 1x1 convolution if the number of input and output channels don't match
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(mid_channels))
            layers.append(nn.ReLU(inplace=True))
        
        # Add a 3x3 convolution
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(mid_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # Add a 1x1 convolution to map the mid channels to the out channels
        layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        x = self.layers(x)
        if self.use_res_connect:
            x += identity
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # Extracting channels from the in_shape tuple
        num_classes = int(out_shape[0])
        stem_channels = 32
        
        # First convolutional layer to reduce spatial dimensions and increase channel count
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(stem_channels)
        self.stem_relu = nn.ReLU(inplace=True)
        self.stem_pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        
        # A stack of residual blocks
        self.blocks = nn.Sequential(
            Block(stem_channels, 64, stride=1, expand_ratio=1),  # First block must have stride 1
            Block(64, 64, stride=2, expand_ratio=4),
            Block(64, 128, stride=2, expand_ratio=2),
            Block(128, 128, stride=1, expand_ratio=1),
            Block(128, 128, stride=1, expand_ratio=1),
            Block(128, 256, stride=2, expand_ratio=2),
            Block(256, 256, stride=1, expand_ratio=1),
            Block(256, 256, stride=1, expand_ratio=1),
            Block(256, 256, stride=1, expand_ratio=1),
            Block(256, 512, stride=2, expand_ratio=2),
            Block(512, 512, stride=1, expand_ratio=1)
        )
        
        # Fully connected layer for classification
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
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
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        x = self.stem_pool(x)
        x = self.blocks(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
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