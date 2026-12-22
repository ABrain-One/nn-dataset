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
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(
            #     Block(32, 32, 3, 1, 1, 1),
            #     Block(32, 32, 3, 1, 1, 1),
            # )
            # ... repeat Block(in_channels, mid_channels, kernel_size, stride, expand_ratio, output_channels)
            # Final block may have different out_channels
            Block(32, 32, 3, 1, 1, 32),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )
        # Train setup
        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        params = sum(p.numel() for p in self.parameters())
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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
    def __init__(self, in_channels, mid_channels, kernel_size, stride, expand_ratio, output_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act1 = nn.ReLU(inplace=True)
        
        self.expand_conv = nn.Conv2d(mid_channels, mid_channels * expand_ratio, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=mid_channels * expand_ratio, bias=False) if expand_ratio > 1 else None
        self.expand_bn = nn.BatchNorm2d(mid_channels * expand_ratio) if expand_ratio > 1 else None
        
        self.conv2 = nn.Conv2d(mid_channels * expand_ratio, output_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(output_channels)
        
        self.skip_add = (stride == 1 and in_channels == output_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        
        if self.expand_conv is not None:
            out = self.expand_conv(out)
            out = self.expand_bn(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.skip_add:
            out = out + x
        
        return out