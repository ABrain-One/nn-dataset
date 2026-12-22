import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depth-wise separable convolution
class SeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(SeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
    
    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # 3 for CIFAR-10 RGB images
        num_classes = int(out_shape[0])  # 10 for CIFAR-10
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        
        # First depth-wise separable block with stride 1 to preserve dimensions
        self.block1 = nn.Sequential(
            SeparableConv(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            SeparableConv(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(128)
        )
        self.block1_proj = nn.Conv2d(32, 128, kernel_size=1, stride=1, bias=False)
        self.block1_skip = nn.ReLU(inplace=True)
        
        # Second depth-wise separable block with stride 2
        self.block2 = nn.Sequential(
            SeparableConv(128, 192, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            SeparableConv(192, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 256, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(256)
        )
        self.block2_proj = nn.Conv2d(128, 256, kernel_size=1, stride=2, bias=False)
        self.block2_skip = nn.ReLU(inplace=True)
        
        # Third depth-wise separable block with stride 2
        self.block3 = nn.Sequential(
            SeparableConv(256, 256, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            SeparableConv(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(512)
        )
        self.block3_proj = nn.Conv2d(256, 512, kernel_size=1, stride=2, bias=False)
        self.block3_skip = nn.ReLU(inplace=True)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        self.lr = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.relu(x)
        
        # First block with skip connection
        residual = self.block1_proj(x)
        x = self.block1(x)
        x += self.block1_skip(residual)
        x = self.relu(x)
        
        # Second block with skip connection
        residual = self.block2_proj(x)
        x = self.block2(x)
        x += self.block2_skip(residual)
        x = self.relu(x)
        
        # Third block with skip connection
        residual = self.block3_proj(x)
        x = self.block3(x)
        x += self.block3_skip(residual)
        x = self.relu(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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