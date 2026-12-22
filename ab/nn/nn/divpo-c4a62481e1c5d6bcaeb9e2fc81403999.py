import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio, use_residual):
        super().__init__()
        self.use_residual = use_residual
        self.expand_ratio = expand_ratio
        intermediate_channels = in_channels * expand_ratio
        self.conv1 = nn.Conv2d(in_channels, intermediate_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(intermediate_channels)
        self.conv2 = nn.Conv2d(intermediate_channels, intermediate_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=intermediate_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(intermediate_channels)
        self.conv3 = nn.Conv2d(intermediate_channels, out_channels, kernel_size=1, bias=False)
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
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.body = nn.Sequential(
            Block(32, 16, kernel_size=3, stride=1, padding=1, expand_ratio=1, use_residual=True),
            Block(16, 24, kernel_size=3, stride=2, padding=1, expand_ratio=6, use_residual=True),
            Block(24, 24, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True),
            Block(24, 40, kernel_size=5, stride=2, padding=2, expand_ratio=6, use_residual=True),
            Block(40, 40, kernel_size=5, stride=1, padding=2, expand_ratio=6, use_residual=True),
            Block(40, 40, kernel_size=5, stride=1, padding=2, expand_ratio=6, use_residual=True),
            Block(40, 80, kernel_size=3, stride=2, padding=1, expand_ratio=6, use_residual=True),
            Block(80, 80, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True),
            Block(80, 80, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True),
            Block(80, 96, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True),
            Block(96, 96, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True),
            Block(96, 112, kernel_size=5, stride=2, padding=2, expand_ratio=6, use_residual=True),
            Block(112, 112, kernel_size=5, stride=1, padding=2, expand_ratio=6, use_residual=True),
            Block(112, 112, kernel_size=5, stride=1, padding=2, expand_ratio=6, use_residual=True),
            Block(112, 192, kernel_size=3, stride=2, padding=1, expand_ratio=6, use_residual=True),
            Block(192, 192, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True),
            Block(192, 192, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True),
            Block(192, 320, kernel_size=3, stride=1, padding=1, expand_ratio=6, use_residual=True)
        )
        
        self.last_conv = nn.Conv2d(320, 1280, kernel_size=1, bias=False)
        self.last_bn = nn.BatchNorm2d(1280)
        self.last_relu = nn.ReLU(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, num_classes)
        
        self.relu = nn.ReLU(inplace=True)
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        
        x = self.body(x)
        
        x = self.last_conv(x)
        x = self.last_bn(x)
        x = self.last_relu(x)
        x = self.avg_pool(x)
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