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
        
        # Pointwise convolution
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(mid_channels))
            layers.append(nn.ReLU(inplace=True))
        
        # Depthwise convolution
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False))
        layers.append(nn.BatchNorm2d(mid_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # Pointwise convolution
        layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        num_classes = int(out_shape[0])  # Number of target classes
        stem_channels = 32
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(stem_channels)
        self.stem_relu = nn.ReLU(inplace=True)
        self.stem_pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        
        # Building inverted residual blocks
        blocks = [
            Block(stem_channels, 16, stride=1, expand_ratio=1),
            Block(16, 24, stride=2, expand_ratio=6),
            Block(24, 40, stride=2, expand_ratio=6),
            Block(40, 80, stride=2, expand_ratio=6),
            Block(80, 112, stride=1, expand_ratio=6),
            Block(112, 192, stride=1, expand_ratio=6),
            Block(192, 320, stride=2, expand_ratio=6),
            nn.Conv2d(320, 1024, kernel_size=1, bias=False),  # Last block expansion
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1280, kernel_size=1, bias=False),  # Final pointwise expansion
            nn.BatchNorm2d(1280),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Conv2d(1280, num_classes, kernel_size=1, bias=True)
        ]
        self.blocks = nn.Sequential(*blocks)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.num_params = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        x = self.stem_pool(x)
        x = self.blocks(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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