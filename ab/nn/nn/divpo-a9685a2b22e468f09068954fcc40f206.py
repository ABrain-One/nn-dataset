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
        # Fuse conv and bn for checkpointing
        fusedconv = (
            nn.Conv2d(
                self.conv1.in_channels,
                self.conv1.out_channels,
                kernel_size=self.conv1.kernel_size,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                bias=True,
            ).requires_grad_(False)
        )
        # Prepare filters
        w_conv = self.conv1.weight.clone().detach()
        w_bn = self.bn1.weight.clone().detach()
        b_bn = self.bn1.bias.clone().detach()
        if self.bn1.eps != 0:
            w_bn = w_bn / torch.sqrt(self.bn1.running_var + self.bn1.eps)
        # Conv is scale and shift of bn
        w_conv.mul_(w_bn.reshape((-1, 1, 1, 1)))
        b_bn.mul_(w_bn.reshape(-1))
        b_bn.add_(-self.bn1.running_mean)
        fusedconv.weight.copy_(w_conv)
        fusedconv.bias.copy_(b_bn)
        return fusedconv

    def exit(self):
        return self.se.exit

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
        b, c, _, _ = x.shape
        y = self.squeeze(x)
        y = y.view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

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
        self.layer3 = nn.Sequential(
            Block(32, 64, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.ReLU6(inplace=True)
        )
        self.layer4 = nn.Sequential(
            Block(64, 64, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer5 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            Block(128, 128, kernel_size=3, padding=1, stride=1, expansion=1),
            nn.ReLU6(inplace=True)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.layer6 = SEBlock(128)
        self.layer7 = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avgpool(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = x.mean(dim=3).mean(dim=2)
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