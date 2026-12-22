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
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(mid_channels))
            layers.append(nn.ReLU(inplace=True))
        layers.extend([
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels correctly
        num_classes = int(out_shape[0])  # Number of target classes
        stem_channels = 32
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(stem_channels)
        self.stem_relu = nn.ReLU(inplace=True)
        self.stem_pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        
        # A sequence of residual blocks
        self.blocks = nn.Sequential(
            Block(stem_channels, 16, stride=1, expand_ratio=1),
            Block(16, 32, stride=2, expand_ratio=4),
            Block(32, 64, stride=2, expand_ratio=4),
            Block(64, 96, stride=1, expand_ratio=4),
            Block(96, 96, stride=1, expand_ratio=6),
            Block(96, 128, stride=2, expand_ratio=4)
        )
        
        # Final convolution and classifier
        self.conv = nn.Conv2d(128, num_classes, kernel_size=1)
        self.num_parameters = sum(p.numel() for p in self.parameters())
        self.classifier = None
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        x = self.stem_pool(x)
        x = self.blocks(x)
        x = self.conv(torch.nn.functional.relu(x))
        x = torch.nn.functional.avg_pool2d(x, kernel_size=x.size()[2:]).squeeze(3).squeeze(2)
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