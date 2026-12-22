import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def fuse(self):
        self.conv.fuse_mask()
        return self

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(32, 32, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(32, 64, kernel_size=3, stride=2, padding=1, dilation=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
        )

        self.layer1 = Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1)
        self.layer2 = nn.Sequential(
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
        )
        self.layer3 = Block(64, 128, kernel_size=3, stride=2, padding=1, dilation=1)
        self.layer4 = Block(128, 128, kernel_size=3, stride=1, padding=1, dilation=1)
        self.layer5 = Block(128, 128, kernel_size=3, stride=1, padding=1, dilation=1)
        self.layer6 = Block(128, 128, kernel_size=3, stride=1, padding=1, dilation=1)
        self.layer7 = Block(128, 128, kernel_size=3, stride=1, padding=1, dilation=1)
        self.layer8 = Block(128, 128, kernel_size=3, stride=1, padding=1, dilation=1)
        self.layer9 = Block(128, 128, kernel_size=3, stride=1, padding=1, dilation=1)
        self.layer10 = Block(128, 128, kernel_size=3, stride=1, padding=1, dilation=1)
        self.layer11 = Block(128, 256, kernel_size=3, stride=2, padding=1, dilation=1)
        self.layer12 = Block(256, 256, kernel_size=3, stride=1, padding=1, dilation=1)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.layer8(x)
        x = self.layer9(x)
        x = self.layer10(x)
        x = self.layer11(x)
        x = self.layer12(x)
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