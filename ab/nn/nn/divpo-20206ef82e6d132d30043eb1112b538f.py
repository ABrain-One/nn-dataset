import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def drop_path(x, drop_prob: float = 0., scale: float = 0.9):
    if drop_prob == 0. or not x.requires_grad:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor * scale

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0., scale: float = 0.9):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale = scale

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.scale)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob, 3):0.3f}'

class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, activation):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = activation

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1, activation=nn.ReLU(inplace=True)):
        super().__init__()
        self.convbnact = ConvBNAct(in_channels, out_channels, kernel_size, stride, padding, groups, activation)
        self.drop_path = DropPath(drop_prob=0.3)

    def forward(self, x):
        x = self.convbnact(x)
        x = self.drop_path(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = ConvBNAct(in_channels, 64, kernel_size=3, stride=1, padding=1, groups=1, activation=nn.ReLU(inplace=True))
        self.layer1 = Block(64, 64, kernel_size=3, stride=1, padding=1, groups=1, activation=nn.ReLU(inplace=True))
        self.layer2 = Block(64, 64, kernel_size=3, stride=1, padding=1, groups=1, activation=nn.ReLU(inplace=True))
        self.layer3 = Block(64, 64, kernel_size=3, stride=1, padding=1, groups=1, activation=nn.ReLU(inplace=True))
        self.layer4 = Block(64, 64, kernel_size=3, stride=1, padding=1, groups=1, activation=nn.ReLU(inplace=True))
        self.layer5 = Block(64, 64, kernel_size=3, stride=1, padding=1, groups=1, activation=nn.ReLU(inplace=True))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()