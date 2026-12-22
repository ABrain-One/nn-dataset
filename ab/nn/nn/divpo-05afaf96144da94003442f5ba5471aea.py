import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    # Basic block inspired by EfficientNet-style blocks
    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size=3, dilation=1):
        super().__init__()
        self.is_pointwise = expand_ratio == 1
        hidden_dim = int(in_channels * expand_ratio)
        layers = []
        
        # Expand
        if expand_ratio != 1:
            layers.append(nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True)
            ))
        
        # Depthwise
        layers.append(nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, padding=dilation, groups=hidden_dim, bias=False, dilation=dilation),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True)
        ))
        
        # Project
        layers.append(nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        ))
        
        self.conv = nn.Sequential(*layers)
        
        # Shortcut
        if self.is_pointwise and stride == 1 and in_channels == out_channels:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            Block(32, 32, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 1, 6),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 1, 6),
            nn.MaxPool2d(2, 2),
            Block(128, 256, 1, 6),
            nn.MaxPool2d(2, 2),
            Block(256, 256, 1, 6),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.blocks = nn.Sequential(
            Block(256, 256, 1, 6),
            Block(256, 256, 1, 6),
            Block(256, 256, 1, 6),
            Block(256, 256, 1, 6),
            Block(256, 256, 1, 6)
        )
        self.classifier = nn.Linear(256 * 4 * 4, num_classes)
        self.momentum = prm.get('momentum', 0.0)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=self.momentum,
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