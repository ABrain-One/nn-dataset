import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio, use_residual):
        super().__init__()
        self.use_residual = use_residual
        intermediate_channels = in_channels * expand_ratio
        
        # First layer: pointwise convolution
        self.conv1 = nn.Conv2d(in_channels, intermediate_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(intermediate_channels)
        self.relu = nn.ReLU6(inplace=True)
        
        # Second layer: depthwise convolution
        self.conv2 = nn.Conv2d(intermediate_channels, intermediate_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=intermediate_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(intermediate_channels)
        
        # Third layer: pointwise convolution
        self.conv3 = nn.Conv2d(intermediate_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Residual connection
        self.identity = nn.Identity()
        if in_channels != out_channels:
            self.identity = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        elif stride != 1:
            self.identity = nn.Conv2d(in_channels, out_channels, kernel_size=stride, stride=stride, bias=False)

    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += self.identity(identity)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        
        self.layers = nn.Sequential(
            Block(32, 64, kernel_size=3, stride=2, padding=1, expand_ratio=1, use_residual=True),
            Block(64, 96, kernel_size=3, stride=2, padding=1, expand_ratio=6, use_residual=True),
            Block(96, 96, kernel_size=2, stride=2, padding=0, expand_ratio=6, use_residual=True),
            Block(96, 128, kernel_size=3, stride=2, padding=1, expand_ratio=6, use_residual=True),
            Block(128, 128, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)
        self.lr = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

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