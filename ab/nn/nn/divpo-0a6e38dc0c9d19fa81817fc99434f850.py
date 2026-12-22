import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = self._build_blocks(in_channels=in_shape[1], out_channels=32, groups=1, repeat=2)
        num_classes = out_shape[0]
        self.classifier = nn.Linear(32, num_classes)
        self.to(device)
        self._set_hyperparameters(prm)

    def _set_hyperparameters(self, prm):
        self.lr = prm['lr']
        self.momentum = prm['momentum']

    def _build_blocks(self, in_channels, out_channels, groups, repeat):
        layers = []
        for _ in range(repeat):
            block = Block(in_channels, out_channels, groups=groups)
            layers.append(block)
            in_channels = out_channels
            out_channels = out_channels * 2 if out_channels < 32 else 32
            groups = groups * 2 if groups < 1 else 1
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.lr,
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

# automatically generated. DO NOT modify manually.