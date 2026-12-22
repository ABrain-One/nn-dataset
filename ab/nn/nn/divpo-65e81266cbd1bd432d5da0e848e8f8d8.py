import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class FastBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        mid_channels = in_channels * expansion
        self.use_shortcut = stride == 1 and in_channels == out_channels
        
        self.expand_conv = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.expand_bn = nn.BatchNorm2d(mid_channels)
        self.activate = nn.ReLU(inplace=True)
        
        self.depthwise_conv = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(mid_channels)
        
        self.reduce_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.reduce_bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        shortcut = x

        out = self.expand_conv(x)
        out = self.expand_bn(out)
        out = self.activate(out)

        out = self.depthwise_conv(out)
        out = self.depthwise_bn(out)
        out = self.activate(out)

        out = self.reduce_conv(out)
        out = self.reduce_bn(out)

        if self.use_shortcut:
            out += shortcut

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]

        self.conv_stem = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn_stem = nn.BatchNorm2d(64)
        self.activate = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.blocks = nn.Sequential(
            FastBlock(64, 64, stride=1),
            FastBlock(64, 64),
            FastBlock(64, 128, stride=2),
            FastBlock(128, 128),
            FastBlock(128, 256, stride=2),
            FastBlock(256, 256),
            FastBlock(256, 256),
            FastBlock(256, 512, stride=2),
            FastBlock(512, 512)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.activate(x)
        x = self.pool(x)

        x = self.blocks(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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