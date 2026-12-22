import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4, drop_rate=0.):
        super().__init__()
        self.stride = stride
        self.drop_rate = drop_rate

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3, stride, 1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.bottleneck(x)
        out = out + self.shortcut(x)
        out = nn.functional.relu6(out, inplace=True)

        if self.drop_rate > 0:
            out = torch.nn.functional.dropout2d(out, p=self.drop_rate, training=self.training)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.block_sizes = [32, 64, 128, 256, 512]
        self.stem_size = 32
        self.in_channels = self.block_sizes[0]
        self.blocks = []

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, self.in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU6(inplace=True)
        )

        drop_rate = prm.get('dropout', 0.0)

        for i, block_size in enumerate(self.block_sizes):
            stride = 2 if i == 0 else 1
            block = Block(self.in_channels, block_size, stride=stride, drop_rate=drop_rate)
            self.blocks.append(block)
            self.in_channels = block_size

        self.blocks = nn.Sequential(*self.blocks)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.in_channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.gap(x)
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