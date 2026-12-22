import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        hidden_dim = int(out_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=kernel_size, padding=padding, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.relu = nn.ReLU6(inplace=True)
        self.conv2 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.se(x)
        return x

    def fuse_conv_bn(self):
        # Fuse conv and bn for optimization
        fusedconv = (
            nn.Conv2d(
                self.conv1.in_channels,
                self.conv1.out_channels,
                kernel_size=self.conv1.kernel_size,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                bias=True
            ).requires_grad_(False).to(self.conv1.weight.device)
        )
        # We do not use torch.nn.utils.fuse_conv_bn_weights because it may not work well
        # with grouped convolution and/or zero padding
        fusedconv.weight.data = self.bn1.weight.data.view(self.bn1.weight.data.size(0), 1, 1, 1) * self.conv1.weight.data + 0.0 * fusedconv.weight.data
        fusedconv.weight.data = fusedconv.weight.data.view(fusedconv.weight.data.size(0), self.bn1.weight.data.size(1), self.conv1.weight.data.size(2), self.conv1.weight.data.size(3))
        fusedconv.bias.data = self.bn1.bias.data + self.bn1.running_mean.data * self.bn1.weight.data.view(-1) / self.bn1.running_std.data.view(-1) * self.conv1.bias.data if self.bn1.weight.data.view(-1) / self.bn1.running_std.data.view(-1) * self.conv1.bias.data is not None else 0.0
        return fusedconv

    def ensure_fused(self):
        # Ensure self.conv1 is fused
        if self.training:
            return
        self.conv1 = self.fuse_conv_bn()
        del self.bn1
        del self.relu

class SEBlock(nn.Module):
    def __init__(self, channel):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channel, channel // 16, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // 16, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        channel_squeezed = self.squeeze(x)
        channel_squeezed = channel_squeezed.view(channel_squeezed.size(0), -1)
        excitation_weights = self.excitation(channel_squeezed)
        excitation_weights = excitation_weights.view(excitation_weights.size(0), -1, 1, 1)
        return x * excitation_weights.expand_as(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 32, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1, expansion=1)
        self.layer2 = nn.Sequential(
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = Block(32, 64, kernel_size=3, padding=1, stride=1)
        self.layer4 = nn.Sequential(
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer5 = nn.Sequential(
            Block(64, 64, kernel_size=3, padding=1, stride=1, expansion=1),
            Block(64, 64, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.ReLU6(inplace=True)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d) or isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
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