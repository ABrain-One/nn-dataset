import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        # Feature extractor
        self.features = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_layer(BasicBlock, 64, 64, 3, momentum=prm.get('momentum', 0.9)),
            nn.MaxPool2d(kernel_size=2, stride=2),
            self._make_layer(BasicBlock, 64, 128, 3, momentum=prm.get('momentum', 0.9)),
            nn.MaxPool2d(kernel_size=2, stride=2),
            self._make_layer(BasicBlock, 128, 256, 3, momentum=prm.get('momentum', 0.9)),
            nn.MaxPool2d(kernel_size=2, stride=2),
            self._make_layer(BasicBlock, 256, 512, 3, momentum=prm.get('momentum', 0.9)),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(512, num_classes)

    def _make_layer(self, block, in_channels, out_channels, blocks, momentum):
        layers = []
        layers.append(nn.BatchNorm2d(in_channels, momentum=momentum))
        layers.append(nn.ReLU(inplace=True))
        layers.append(block(in_channels, out_channels, momentum=momentum))
        for _ in range(1, blocks):
            layers.append(nn.BatchNorm2d(out_channels, momentum=momentum))
            layers.append(nn.ReLU(inplace=True))
            layers.append(block(out_channels, out_channels, momentum=momentum))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, momentum):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels, momentum=momentum)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=momentum)
        self.sequential = nn.Sequential() if in_channels == out_channels else self._build_projection(in_channels, out_channels, momentum)

    def _build_projection(self, in_channels, out_channels, momentum):
        return nn.Sequential(
            nn.BatchNorm2d(in_channels, momentum=momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if hasattr(self, 'sequential'):
            identity = self.sequential(x)
        out += identity
        out = self.relu(out)
        return out