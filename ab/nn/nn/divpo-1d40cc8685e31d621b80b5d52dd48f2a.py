import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, 3, 2, 1),
            Block(32, 32, 3, 1, 1),
            Block(32, 64, 3, 2, 1),
            Block(64, 64, 3, 1, 1)
        )
        self.block1 = nn.Sequential(
            Block(64, 64, 3, 1, 1),
            Block(64, 64, 3, 1, 1)
        )
        self.down1 = nn.Sequential(
            Block(64, 128, 3, 2, 1),
            Block(128, 128, 3, 1, 1)
        )
        self.block2 = nn.Sequential(
            Block(128, 128, 3, 1, 1),
            Block(128, 128, 3, 1, 1)
        )
        self.down2 = nn.Sequential(
            Block(128, 256, 3, 2, 1),
            Block(256, 256, 3, 1, 1)
        )
        self.block3 = nn.Sequential(
            Block(256, 256, 3, 1, 1),
            Block(256, 256, 3, 1, 1)
        )
        self.down3 = nn.Sequential(
            Block(256, 512, 3, 2, 1),
            Block(512, 512, 3, 1, 1)
        )
        self.block4 = nn.Sequential(
            Block(512, 512, 3, 1, 1),
            Block(512, 512, 3, 1, 1)
        )
        self.down4 = nn.Sequential(
            Block(512, 512, 3, 2, 1),
            Block(512, 512, 3, 1, 1)
        )
        self.block5 = nn.Sequential(
            Block(512, 512, 3, 1, 1),
            Block(512, 512, 3, 1, 1)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.down1(x)
        x = self.block2(x)
        x = self.down2(x)
        x = self.block3(x)
        x = self.down3(x)
        x = self.block4(x)
        x = self.down4(x)
        x = self.block5(x)
        x = self.down4(x)
        x = self.block5(x)
        x = self.down4(x)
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