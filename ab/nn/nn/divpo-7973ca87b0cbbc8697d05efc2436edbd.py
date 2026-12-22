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
        self.residual = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU6(inplace=True)(self.bottleneck(x) + self.residual(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.kernel_sizes = [3, 3, 3, 3, 3, 3, 3]
        self.channels = [16, 32, 64, 128, 256, 512, 512]
        self.expansions = [1, 6, 6, 6, 6, 6, 6]
        self.blocks = [Block(self.channels[0], self.channels[0], stride=1, expansion=self.expansions[0])]
        self.blocks.extend([Block(self.channels[i], self.channels[i + 1], stride=2, expansion=self.expansions[i + 1]) for i in range(len(self.channels) - 1)])

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, self.channels[0], kernel_size=self.kernel_sizes[0], padding=1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU6(inplace=True),
            *self.blocks
        )
        self.classifier = nn.Linear(self.channels[-1], num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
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

# This is the only part of the code that should be exported
class fast_efficient_net_lite3_channel_32:
    def __init__(self):
        self.pretrained = False

    def train_setup(self, prm):
        num_classes = 10
        in_shape = (3, 32, 32)
        self.model = Net([3, 32, 32], out_shape=(num_classes,), prm=prm, device='cpu')

    def learn(self, data_roll):
        self.model.learn(data_roll)