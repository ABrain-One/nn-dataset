import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.stem = nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layers = nn.Sequential(
            Block(64, 64, stride=1, groups=64, expansion=1, prm=prm),
            Block(64, 128, stride=2, groups=16, expansion=4, prm=prm),
            Block(128, 256, stride=2, groups=32, expansion=3, prm=prm),
            Block(256, 512, stride=2, groups=64, expansion=4, prm=prm)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.maxpool(x)
        x = self.layers(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, groups, expansion, prm):
        super(Block, self).__init__()
        hidden_dim = in_channels * expansion
        self.use_shortcut = stride == 1 and in_channels == out_channels
        self.expand_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False) if expansion > 1 else nn.Identity()
        self.group_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.group_norm = nn.GroupNorm(groups, hidden_dim)
        self.contract_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.activation = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity() if self.use_shortcut else nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        identity = x
        x = self.expand_conv(x)
        x = self.group_conv(x)
        x = self.group_norm(x)
        x = self.activation(x)
        x = self.contract_conv(x)
        x += self.shortcut(identity)
        x = self.activation(x)
        return x