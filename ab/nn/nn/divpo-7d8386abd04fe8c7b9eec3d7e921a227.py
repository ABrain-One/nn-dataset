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

        self.use_resdiual = self.expand_ratio != 1 and stride == 1
        self.input_channels = int(in_channels * expansion)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, self.input_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.input_channels),
            nn.ReLU6(inplace=True),

            nn.Conv2d(self.input_channels, self.input_channels, 3, stride, 1, groups=self.input_channels, bias=False),
            nn.BatchNorm2d(self.input_channels),
            nn.ReLU6(inplace=True),

            nn.Conv2d(self.input_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        if self.use_resdiual:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        if self.use_resdiual:
            out = self.conv(x)
            out = out + self.residual(x)
        else:
            out = self.conv(x)
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 2),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            nn.Sequential(
                nn.Conv2d(32, 32, 3, 1, 1, groups=32, bias=False),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, 1, 1, 0, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU6(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(32, 32, 3, 1, 1, groups=32, bias=False),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, 1, 1, 0, bias=False),
                nn.BatchNorm2d(32)
            )
        )
        self.layer1 = Block(32, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, 7)
        self.layer3 = self._make_layer(128, 256, 2, 7)
        self.layer4 = self._make_layer(256, 512, 2, 7)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, in_channels, out_channels, stride, num_blocks):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(Block(out_channels, out_channels, 1, 6))
        return nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.flatten(1)
        return self.classifier(out)

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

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