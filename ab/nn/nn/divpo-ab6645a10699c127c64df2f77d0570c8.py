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
        
        # Expansion phase (proposed in MobileNetv2)
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(mid_channels))
            layers.append(nn.ReLU(inplace=True))
        
        # Depthwise Convolution
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False))
        layers.append(nn.BatchNorm2d(mid_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # Squeezing and Excitation (not used here for simplicity)
        
        # Projection phase (with 1x1 conv)
        layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        self.features = nn.Sequential(*layers)
    
    def forward(self, x):
        identity = x
        x = self.features(x)
        if self.use_res_connect:
            x += identity
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        
        # Compute dimensions after first convolution
        self.conv_stem = nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.norm = nn.BatchNorm2d(16)
        self.feature_map_size = in_shape[2] // 2  # Height and width reduced by half due to stride=2
        self.feature_map_channels = 16
        
        # Building Blocks/Residual Layers
        self.blocks = nn.Sequential(
            Block(16, 32, stride=2, expand_ratio=1),  # 32 channels, feature map size // 2
            Block(32, 64, stride=2, expand_ratio=4),  # 64 channels, feature map size // 4
            Block(64, 128, stride=2, expand_ratio=4), # 128 channels, feature map size // 8
            Block(128, 256, stride=2, expand_ratio=4),# 256 channels, feature map size // 16
            Block(256, 512, stride=1, expand_ratio=6)  # 512 channels, feature map size unchanged
        )
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.act(x)
        x = self.norm(x)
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