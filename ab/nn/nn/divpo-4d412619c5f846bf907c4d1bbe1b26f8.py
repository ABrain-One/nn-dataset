import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, act=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels)
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1)
        self.layer2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(32, 64, kernel_size=3, padding=1, stride=1)
        )
        self.layer3 = nn.Sequential(
            Block(64, 64, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(2, 2)
        )
        self.layer4 = Block(64, 128, kernel_size=3, padding=1, stride=1)
        self.layer5 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(128, 128, kernel_size=3, padding=1, stride=1)
        )
        self.layer6 = Block(128, 256, kernel_size=3, padding=1, stride=1)
        self.layer7 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(256, 256, kernel_size=3, padding=1, stride=1)
        )
        self.layer8 = Block(256, 512, kernel_size=3, padding=1, stride=1)
        self.layer9 = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes)
        )
        # Use prm.get('dropout', 0.0) or prm.get('weight_decay', 0.0) ONLY if you also list them in supported_hyperparameters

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(in_channels={self.in_channels}, num_classes={self.num_classes})'

def check_shape(shape):
    assert len(shape) == 4, 'Expected (N, C, H, W) or (C, H, W) shape, but got {}'.format(shape)

def validate_shape(in_shape):
    check_shape(in_shape)
    if len(in_shape) == 4:
        return in_shape[1:]
    return in_shape

def supported_hyperparameters():
    return {'lr', 'momentum'}