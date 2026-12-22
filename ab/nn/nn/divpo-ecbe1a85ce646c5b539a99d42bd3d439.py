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

        hidden_channel = int(in_channels * expansion)
        self.use_resnet = expansion != 1

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),

            nn.Conv2d(hidden_channel, hidden_channel, 3, stride, 1, groups=hidden_channel, bias=False),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),

            nn.Conv2d(hidden_channel, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        if self.use_resnet:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Sequential()

    def forward(self, x):
        if self.use_resnet:
            out = self.conv(x)
            out = out + self.residual(x)
        else:
            out = self.conv(x)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),

            Block(32, 32, expansion=1),
            Block(32, 32, expansion=1),

            Block(32, 64, stride=2, expansion=6),
            Block(64, 64, expansion=6),
            Block(64, 64, expansion=6),
            Block(64, 64, expansion=6),

            Block(64, 128, stride=2, expansion=6),
            Block(128, 128, expansion=6),
            Block(128, 128, expansion=6),
            Block(128, 128, expansion=6),
            Block(128, 128, expansion=6),
            Block(128, 128, expansion=6),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(128, 1024, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, num_classes, 1, 1, 0)
        )

        self._initialize_weights()

        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.classifier(x)
        x = x.flatten(1)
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

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)