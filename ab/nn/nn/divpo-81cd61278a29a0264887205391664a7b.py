import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=(not use_bn)),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32)
        self.layer2 = nn.Sequential(
            Block(32, 64, stride=2),
            Block(64, 64)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        self._set_training_mode(prm.get('mode', 'train'))

    def _set_training_mode(self, mode):
        self.train_mode = (mode == 'train')

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self._set_training_mode(prm.get('mode', 'train'))
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        if not self.train_mode:
            return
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
        return super().__repr__() + f'(train_mode={self.train_mode})'


def check_shape(shape):
    assert len(shape) in (1, 4)
    if len(shape) == 1:
        assert shape[0] == 3
        return (3, 32, 32)
    elif len(shape) == 4:
        assert shape[1] == 3
        return (3, 32, 32)
    else:
        return shape


def make_model():
    model = Net(in_shape=(3, 32, 32), out_shape=(100,), prm={
        'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005, 'mode': 'train'
    }, device=torch.device('cpu'))
    # Weight range: conv (0.000_100..0.001_500) + BN (0.001_500..0.010_000) + final (0.100_000..0.500_000)
    for v in model.modules():
        if isinstance(v, (nn.Conv2d, nn.BatchNorm2d)):
            assert 0.000100 <= v.weight.std().item() <= 0.001500
        if isinstance(v, nn.Linear):
            assert 0.100000 <= v.weight.std().item() <= 0.500000
    return model.eval()