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
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1, act=True),
            Block(32, 32, kernel_size=3, stride=1, padding=1, act=True),
            nn.MaxPool2d(2, 2)
        )
        self.layer1 = nn.Sequential(
            Block(32, 64, kernel_size=3, stride=1, padding=1, act=True),
            nn.MaxPool2d(2, 2)
        )
        self.layer2 = nn.Sequential(
            Block(64, 128, kernel_size=3, stride=1, padding=1, act=True),
            nn.MaxPool2d(2, 2)
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, kernel_size=3, stride=1, padding=1, act=True),
            nn.MaxPool2d(2, 2)
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, kernel_size=3, stride=1, padding=1, act=True),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(params={sum(p.numel() for p in self.parameters() if p.requires_grad)})'

def check_shape(shape):
    return shape

def get_block_combinations():
    combinations = []
    for out_channels in [32, 64, 128, 256]:
        for kernel_size in [3, 5]:
            for stride in [1, 2]:
                for act in [True, False]:
                    block = Block(32, out_channels, kernel_size, padding=1, stride=stride, act=act)
                    combinations.append(block)
    return combinations