import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = int(round(in_channels * expand_ratio))
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = self.build_features(in_channels, prm)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, num_classes)

        self._last_channels = None

    def build_features(self, in_channels: int, prm: dict) -> nn.Sequential:
        layers = []
        layers += [
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]

        # MobileNetV2-like inverted residual blocks
        # Define a single block to avoid repeating the whole block definition
        def make_block(in_channels, out_channels, stride):
            return InvertedResidual(in_channels, out_channels, stride, expand_ratio=3)

        # Using a list comprehension to define all blocks with different out_channels
        block_args = [
            (32, 16, 1),
            (16, 24, 2),
            (24, 32, 2),
            (32, 64, 2),
            (64, 96, 1),
            (96, 160, 2),
            (160, 320, 1),
            (320, 1280, 1),
        ]
        for prev_channels, out_channels, stride in block_args:
            layers.append(make_block(prev_channels, out_channels, stride))

        self._last_channels = 1280
        self._last_channel = 1280
        self.features = nn.Sequential(*layers)

        return self.features

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def check_accuracy(loader, model, device="cuda"):
    num_correct = 0
    num_samples = 0
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            scores = model(x)
            _, preds = scores.max(1)
            num_correct += (preds == y).sum()
            num_samples += preds.size(0)

    model.train()
    return num_correct.float() / num_samples


def train_one_epoch(loader, model, optimizer, device="cuda"):
    model = model.to(device)
    model.train()
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        scores = model(x)
        loss = F.cross_entropy(scores, y)
        loss.backward()
        optimizer.step()

def get_model(in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> torch.nn.Module:
    model = Net(in_shape, out_shape, prm, device)
    return model

# Dummy definition to make it work with the current infrastructure
class Block:
    def __init__(self):
        pass
    def train_setup(self, prm):
        pass
    def learn(self, data):
        pass