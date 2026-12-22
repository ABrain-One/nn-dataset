import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        hidden_dim = int(out_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x

    def fuse(self):
        if isinstance(self.bn1, nn.BatchNorm2d):
            fused_conv = torch.nn.Conv2d(
                self.conv1.in_channels,
                self.conv1.out_channels,
                self.conv1.kernel_size,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                groups=self.conv1.groups,
                bias=True
            )
            fused_conv.weight.data = self.conv1.weight.data
            fused_conv.bias.data = self.bn1.weight.data / (torch.sqrt(self.bn1.running_var + self.bn1.eps) + self.bn1.eps) * self.bn1.bias.data + self.bn1.running_mean.data
            return nn.Sequential(
                fused_conv,
                self.act,
                self.conv2,
                nn.BatchNorm2d(self.conv2.out_channels, momentum=0.01, eps=0.001)
            )
        else:
            return self

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(Block(32, 32, expansion=1), Block(32, 32, expansion=1))
        self.layer2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(32, 64, expansion=6),
            Block(64, 64, expansion=6)
        )
        self.layer3 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(64, 128, expansion=6),
            Block(128, 128, expansion=6)
        )
        self.layer4 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(128, 256, expansion=6),
            Block(256, 256, expansion=6)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        in_channels = 256 * 6 * 6
        num_classes = int(out_shape[0])
        self.classifier = nn.Linear(in_channels, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()