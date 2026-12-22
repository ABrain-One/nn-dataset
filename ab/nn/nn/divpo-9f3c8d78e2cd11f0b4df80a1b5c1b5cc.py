import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        self.bottleneck = True
        self.block_type = "bottleneck"
        self.expand_ratio = expansion
        self.expand_channels = in_channels * expansion

        self.use_conv = True
        if self.use_conv:
            self.conv1 = nn.Conv2d(in_channels, self.expand_channels, 1, 1, 0, bias=False)
            self.bn1 = nn.BatchNorm2d(self.expand_channels)
            self.conv2 = nn.Conv2d(self.expand_channels, self.expand_channels, 3, stride, 1, groups=self.expand_channels, bias=False)
            self.bn2 = nn.BatchNorm2d(self.expand_channels)
            self.conv3 = nn.Conv2d(self.expand_channels, out_channels, 1, 1, 0, bias=False)
            self.bn3 = nn.BatchNorm2d(out_channels)
        else:
            self.bottleneck = False
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        if self.use_conv:
            out = self.bn1(self.conv1(x))
            out = self.relu(out)
            out = self.bn2(self.conv2(out))
            out = self.relu(out)
            out = self.bn3(self.conv3(out))
        else:
            out = self.bn1(self.conv1(x))
            out = self.relu(out)
            out = self.bn2(self.conv2(out))
            out = self.relu(out)
            out = self.bn3(self.conv3(out))

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.blocks = nn.Sequential(
            Block(256, 256, expansion=2),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4),
            Block(256, 256, expansion=4)
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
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