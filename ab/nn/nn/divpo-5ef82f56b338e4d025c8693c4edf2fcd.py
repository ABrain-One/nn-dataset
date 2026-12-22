import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        self.use_resnet_block = expansion != 1

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        if self.use_resnet_block:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Sequential()

    def forward(self, x):
        if self.use_resnet_block:
            out = self.conv(x)
            out += self.residual(x)
        else:
            out = self.conv(x)
        return torch.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, expansion=6),
            Block(32, 32, expansion=6),
            nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU6(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU6(inplace=True),
                nn.Conv2d(32, 32, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(32),
                nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
            )
        )
        self.layer1 = Block(32, 64, stride=1, expansion=6)
        self.layer2 = nn.Sequential(
            Block(64, 128, stride=1, expansion=6),
            Block(128, 128, expansion=6),
            nn.Sequential(
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU6(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=128, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU6(inplace=True),
                nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(128),
                nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
            )
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=1, expansion=6),
            Block(256, 256, expansion=6),
            Block(256, 256, expansion=6),
            nn.Sequential(
                nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU6(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, groups=256, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU6(inplace=True),
                nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(256),
                nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
            )
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.01, a=-0.01, b=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.01, a=-0.01, b=0.01)
                nn.init.zeros_(m.bias)

        self.criteria = (nn.CrossEntropyLoss().to(device),)

    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = out.flatten(1)
        return self.classifier(out)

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

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)