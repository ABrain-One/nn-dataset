import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        hidden_dim = int(out_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_channels)
        self.skip = (in_channels == out_channels) and (stride == 1)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)
        if self.skip:
            out = out + x
        return self.relu(out)

    def fuse_conv_bn(self):
        # Fuse conv and bn for checkpointing
        fused = (self.conv1.weight.shape[1] == 1)
        if not fused:
            w = self.conv1.weight.squeeze(dim=1)
            m = torch.nn.BatchNorm2d(w.shape[0], momentum=0.01, eps=1e-3)
            m.weight.data.copy_(self.bn1.weight)
            m.bias.data.copy_(self.bn1.bias)
            m.running_mean.data.copy_(self.bn1.running_mean)
            m.running_var.data.copy_(self.bn1.running_var)
            self.conv1 = nn.Conv2d(w.shape[0], w.shape[0], kernel_size=1, stride=1, padding=0)
            self.conv1.weight.data.copy_(w)
            self.bn1 = m
        w = self.conv2.weight
        m = torch.nn.BatchNorm2d(w.shape[0], momentum=0.01, eps=1e-3)
        m.weight.data.copy_(self.bn2.weight)
        m.bias.data.copy_(self.bn2.bias)
        m.running_mean.data.copy_(self.bn2.running_mean)
        m.running_var.data.copy_(self.bn2.running_var)
        self.conv2 = m
        w = self.conv3.weight.squeeze(dim=1)
        m = torch.nn.BatchNorm2d(w.shape[0], momentum=0.01, eps=1e-3)
        m.weight.data.copy_(self.bn3.weight)
        m.bias.data.copy_(self.bn3.bias)
        m.running_mean.data.copy_(self.bn3.running_mean)
        m.running_var.data.copy_(self.bn3.running_var)
        self.conv3 = m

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
        out = self.squeeze(x)
        out = out.view(b, c)
        out = self.excitation(out).view(b, c, 1, 1)
        return out * x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, expansion=1)
        self.layer2 = Block(32, 32, expansion=1)
        self.layer3 = Block(32, 64, kernel_size=3, padding=1, stride=1)
        self.layer4 = Block(64, 64, expansion=1)
        self.layer5 = Block(64, 64, expansion=1)
        self.layer6 = Block(64, 128, kernel_size=3, padding=1, stride=1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)

        for layer in self.stem:
            if isinstance(layer, Block):
                layer.fuse_conv_bn()

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.avg_pool(x)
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