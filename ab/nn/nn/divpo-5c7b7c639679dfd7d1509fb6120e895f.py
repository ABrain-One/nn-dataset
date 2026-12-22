import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, use_residual):
        super().__init__()
        mid_channels = out_channels // expansion
        self.use_residual = use_residual
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.relu = nn.ReLU(inplace=True)
        
        if use_residual:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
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

        if self.use_residual:
            identity = self.shortcut(x)

        out += identity
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.num_blocks = [2, 2, 2, 2]
        self.filter_sizes = [64, 128, 256, 512]
        self.strides = [1, 2, 2, 2]
        self.expansions = [1, 4, 4, 4]
        
        self.in_channels = in_channels
        self.out_channels = self.filter_sizes[0]
        self.stem = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=7, stride=self.strides[0], padding=3)
        self.bn = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.layers = nn.Sequential(
            BottleneckBlock(self.out_channels, self.filter_sizes[1], self.strides[1], self.expansions[1], use_residual=True),
            BottleneckBlock(self.filter_sizes[1], self.filter_sizes[1], 1, self.expansions[1], use_residual=True),
            BottleneckBlock(self.filter_sizes[1], self.filter_sizes[2], self.strides[2], self.expansions[2], use_residual=True),
            BottleneckBlock(self.filter_sizes[2], self.filter_sizes[3], self.strides[3], self.expansions[3], use_residual=True),
            BottleneckBlock(self.filter_sizes[3], self.filter_sizes[3], 1, self.expansions[3], use_residual=True),
            BottleneckBlock(self.filter_sizes[3], self.filter_sizes[3], 1, self.expansions[3], use_residual=True),
            BottleneckBlock(self.filter_sizes[3], self.filter_sizes[3], 1, self.expansions[3], use_residual=True)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.filter_sizes[3], num_classes)
        # Use prm.get('dropout', 0.0) or prm.get('weight_decay', 0.0) ONLY if you also list them in supported_hyperparameters

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.layers(x)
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