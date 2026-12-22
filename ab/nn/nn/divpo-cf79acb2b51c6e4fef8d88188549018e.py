import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            # Layer 0: pointwise
            nn.Conv2d(in_channels=in_channels, out_channels=in_channels * expansion, kernel_size=1, stride=1, padding=0, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            # Layer 1: depthwise
            nn.Conv2d(in_channels=in_channels * expansion, out_channels=in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            # Layer 2: pointwise
            nn.Conv2d(in_channels=in_channels * expansion, out_channels=out_channels, kernel_size=1, stride=1, padding=0, groups=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.anchor_image = in_shape[0]
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            # 1-layer: 32M
            # 32*32*32 -> 16*16*32
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            # 1-layer: 32M
            # 16*16*32 -> 16*16*32
            Block(in_channels=32, out_channels=32, stride=1),
            # 1-layer: 64M
            # 16*16*32 -> 8*8*64
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            # 2-layers: 64M + 96M
            # 8*8*64 -> 8*8*128
            Block(in_channels=64, out_channels=64, stride=1),
            # 8*8*128 -> 8*8*96
            Block(in_channels=64, out_channels=96, stride=2),
            # 3-layers: 96M + 96M + 160M
            # 8*8*96 -> 4*4*192
            Block(in_channels=96, out_channels=96, stride=1),
            # 4*4*192 -> 4*4*96
            Block(in_channels=96, out_channels=96, stride=1),
            # 4*4*96 -> 4*4*160
            Block(in_channels=96, out_channels=160, stride=2),
        )
        self.classifier = nn.Linear(160, num_classes)
        self._reset_parameters()

        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def _reset_parameters(self):
        for item in self.stem:
            if isinstance(item, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(item.weight, mean=0, std=0.01)
                if item.bias is not None:
                    nn.init.zeros_(item.bias)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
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