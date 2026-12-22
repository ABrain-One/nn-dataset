import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

    def fuse(self):
        # Fuse batchnorm and relu
        fused_conv = torch.nn.Conv2d(
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.conv.groups,
            bias=True,
        ).requires_grad_(False)

        fused_conv.weight.data = (
            self.conv.weight.data + self.bn.weight.data.view(self.conv.out_channels, 1, 1, 1)
        ).view(fused_conv.weight.shape)
        fused_conv.bias.data = self.bn.bias.data + self.conv.bias.data

        # Copy running stats
        fused_conv._mean = self.bn.running_mean
        fused_conv._var = self.bn.running_var

        self.__class__ = nn.Conv2d
        self.conv = fused_conv
        self.bn = None

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        in_channels = self.in_channels

        # Define the base architecture
        layers += [
            Block(in_channels, 64, 3, 1, 1),
            Block(64, 64, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 3, 1, 1),
            Block(128, 128, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, 3, 1, 1),
            Block(256, 256, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(256, 512, 3, 1, 1),
            Block(512, 512, 3, 1, 1),
            nn.MaxPool2d(2, 2),
        ]
        self._last_channels = 512
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()