import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 1),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3, stride=stride, padding=1, groups=in_channels * expansion),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, 1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.blocks = self.build_blocks()
        self.classifier = nn.Linear(32, self.num_classes)

        self._create_mobilenet_v3_large_like(self.in_channels, self.num_classes)

    def build_blocks(self):
        blocks = []
        blocks.append(Block(self.in_channels, 16, stride=2, expansion=4))
        blocks.append(Block(16, 24, stride=2))
        blocks.append(Block(24, 32, stride=2))
        blocks.append(Block(32, 48, stride=2))
        blocks.append(Block(48, 64, stride=2))
        blocks.append(Block(64, 96, stride=2))
        blocks.append(Block(96, 128, stride=2))
        blocks.append(Block(128, 160, stride=2))
        blocks.append(Block(160, 240, stride=2))
        blocks.append(Block(240, 320, stride=2))
        return nn.Sequential(*blocks)

    def _create_mobilenet_v3_large_like(self, in_channels, num_classes):
        self.features = nn.Sequential(
            Block(in_channels, 16, stride=2, expansion=4),
            Block(16, 24, stride=2),
            Block(24, 32, stride=2),
            Block(32, 48, stride=2),
            Block(48, 64, stride=2),
            Block(64, 96, stride=2),
            Block(96, 128, stride=2),
            Block(128, 160, stride=2),
            Block(160, 240, stride=2),
            Block(240, 320, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(320, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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