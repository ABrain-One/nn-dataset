import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1, 1), Block(32, 32, 3, 1, 1, 1, 1))
            # ... repeat Block(in_channels, mid_channels, kernel_size, stride, expand_ratio, out_channels=out_channels, act=True) 6-10 times
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # ... more blocks ...
        )
        # Adaptive average pooling and fully connected layer for classification
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

class Block(nn.Module):
    def __init__(self, in_channels, mid_channels, kernel_size, stride, expand_ratio, out_channels=None, act=True):
        super().__init__()
        out_channels = out_channels or in_channels
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size, stride, pad, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act1 = nn.ReLU(inplace=True) if act else None
        self.conv2 = nn.Conv2d(mid_channels, out_channels, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU(inplace=True) if act else None
        if expand_ratio != 1:
            self.conv3 = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
            self.bn3 = nn.BatchNorm2d(out_channels)
        self.skip = out_channels == in_channels and stride == 1

    def forward(self, x):
        r = x
        if hasattr(self, 'conv1'):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.act1(x) if self.act1 else x
        if hasattr(self, 'conv2'):
            x = self.conv2(x)
            x = self.bn2(x)
            x = self.act2(x) if self.act2 else x
        if hasattr(self, 'conv3'):
            r = self.conv3(r)
            r = self.bn3(r)
        return x + r if self.skip else x