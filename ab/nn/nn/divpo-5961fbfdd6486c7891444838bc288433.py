import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Bottleneck residual block
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expansion = expansion
        self.compress_conv = nn.Conv2d(in_channels, out_channels // self.expansion, kernel_size=1, stride=1, padding=0)
        self.compress_bn = nn.BatchNorm2d(out_channels // self.expansion)
        self.conv = nn.Conv2d(out_channels // self.expansion, out_channels // self.expansion, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels // self.expansion)
        self.activate = nn.ReLU(inplace=True)
        self.expand_conv = nn.Conv2d(out_channels // self.expansion, out_channels, kernel_size=1, stride=1, padding=0)
        self.expand_bn = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0)
        
    def forward(self, x):
        identity = x
        
        out = self.compress_conv(x)
        out = self.compress_bn(out)
        out = self.activate(out)
        
        out = self.conv(out)
        out = self.bn(out)
        out = self.activate(out)
        
        out = self.expand_conv(out)
        out = self.expand_bn(out)
        
        out += self.shortcut(identity)
        out = self.activate(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        stem_channels = 16
        
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3)
        self.activate = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.body = nn.Sequential(
            Bottleneck(stem_channels, 64, stride=1, expansion=4),
            Bottleneck(64, 64, stride=1, expansion=4),
            Bottleneck(64, 128, stride=2, expansion=4),
            Bottleneck(128, 128, stride=1, expansion=4),
            Bottleneck(128, 256, stride=2, expansion=4),
            Bottleneck(256, 256, stride=1, expansion=4),
            Bottleneck(256, 512, stride=2, expansion=4),
            Bottleneck(512, 512, stride=1, expansion=4)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.activate(x)
        x = self.pool(x)
        x = self.body(x)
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