import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1, activation=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True) if activation else None

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.activation is not None:
            x = self.activation(x)
        return x

    def fuse(self):
        # Fuse conv and bn layers
        fusedconv = nn.Conv2d(
            in_channels=self.conv.in_channels,
            out_channels=self.conv.out_channels,
            kernel_size=self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.conv.groups,
            bias=True
        ).requires_grad_(False)

        # get affine parameters
        weight = self.conv.weight.clone().view(self.conv.out_channels, -1).transpose(0, 1)
        bias = self.conv.bias if self.conv.bias is None else self.conv.bias.clone()
        running_mean = self.bn.running_mean
        running_var = self.bn.running_var
        eps = self.bn.eps
        std = (running_var + eps).sqrt()
        gamma = weight
        beta = bias - gamma.mul(running_mean)
        gamma = gamma.div(std)
        std = std.mul(gamma)
        weight = weight.mul(std).add(beta).view(self.conv.weight.shape)
        fusedconv.weight.copy_(weight)
        return fusedconv

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, 2)
        )

        self.layer1 = nn.Sequential(
            Block(32, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, 2)
        )

        self.layer2 = nn.Sequential(
            Block(32, 64, kernel_size=3, stride=1, padding=1, groups=32),
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, 2)
        )

        self.layer3 = nn.Sequential(
            Block(64, 128, kernel_size=3, stride=1, padding=1, groups=64),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, 2)
        )

        self.layer4 = nn.Sequential(
            Block(128, 256, kernel_size=3, stride=1, padding=1, groups=128),
            Block(256, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, 2)
        )

        self.layer5 = nn.Sequential(
            Block(256, 512, kernel_size=3, stride=1, padding=1, groups=256),
            Block(512, 512, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveMaxPool2d((6, 6))
        )

        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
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
            self.optimizer.step()