import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = nn.Sequential(
            Block(in_shape[1], 32),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32),
            Block(32, 64, 2),
            Block(64, 64),
            Block(64, 128, 2),
            Block(128, 128),
            Block(128, 256, 2),
            Block(256, 256)
        )
        self.classifier = nn.Linear(256, out_shape[0])

    def forward(self, x):
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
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

class WeightedSumAttention(nn.Module):
    def __init__(self, in_channels):
        super(WeightedSumAttention, self).__init__()
        self.weight_conv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)

    def forward(self, x):
        weight = self.weight_conv(x)
        weight = torch.sigmoid(weight)
        return torch.sum(x * weight, dim=1, keepdim=True)

class AttentionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion=4):
        super(AttentionBlock, self).__init__()
        self.block = nn.Sequential(
            Block(in_channels, out_channels, stride, expansion),
            WeightedSumAttention(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return x + self.block(x)

class AttentionMobileNet(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(AttentionMobileNet, self).__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 1),
            AttentionBlock(32, 64, 2),
            Block(64, 64, 2),
            Block(64, 128, 2),
            Block(128, 128),
            Block(128, 256, 2),
            Block(256, 256)
        )
        self.classifier = nn.Linear(256, out_shape[0])

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        return self.classifier(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}