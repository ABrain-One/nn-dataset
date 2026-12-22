import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.expand_ratio = expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        hidden_dim = in_channels * expand_ratio
        layers = []
        
        # If expand ratio > 1, add a 1x1 convolution
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        
        # Add 3x3 convolution
        layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        
        # Add 1x1 convolution to map back to out_channels
        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False))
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm2d(32)
        
        # A sequence of residual blocks
        self.blocks = nn.Sequential(
            Block(32, 16, stride=1, expand_ratio=1),  # First block must have stride 1
            nn.Sequential(
                Block(16, 16, stride=2, expand_ratio=4),
                Block(16, 16, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(16, 32, stride=2, expand_ratio=4),
                Block(32, 32, stride=1, expand_ratio=4),
                Block(32, 32, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(32, 64, stride=2, expand_ratio=4),
                Block(64, 64, stride=1, expand_ratio=4),
                Block(64, 64, stride=1, expand_ratio=4),
                Block(64, 64, stride=1, expand_ratio=4)
            )
        )
        
        # Average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)
        
        # Use lr or momentum ONLY if you also list them in supported_hyperparameters
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.bn(x)
        x = self.blocks(x)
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
            self.optimizer.step()