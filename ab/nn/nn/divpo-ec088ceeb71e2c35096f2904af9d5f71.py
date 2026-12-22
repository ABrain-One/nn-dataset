import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
        )
        self.layer1 = nn.Sequential(Block(128, 128), Block(128, 128))
        self.layer2 = nn.Sequential(Block(128, 256, stride=2), Block(256, 256))
        self.layer3 = nn.Sequential(Block(256, 256), Block(256, 256), Block(256, 256))
        self.layer4 = nn.Sequential(Block(256, 512, stride=2), Block(512, 512))
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self._last_channels = 512

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net({self._last_channels} -> {self._last_channels})'

def check_shape(shape):
    assert len(shape) in (1, 3)
    assert shape[0] in (1, 3)

def get_equivalent_channels(shape):
    check_shape(shape)
    return shape[0] if len(shape) == 3 else 3

def fetch_first_layer():
    return Block(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)

def get_model_size(m):
    return sum(p.numel() for p in m.parameters())

def ensure_minimality(model):
    layers = [model.stem] + model.layer1 + model.layer2 + model.layer3 + model.layer4
    while get_model_size(model) > 500000:
        for l in layers:
            for block in l:
                if isinstance(block, nn.BatchNorm2d):
                    block.momentum = 0.8
                    break
            if get_model_size(model) <= 500000:
                break
    return model

def create_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    fetch_first_layer().in_channels = get_equivalent_channels(in_shape)
    model = ensure_minimality(model)
    return model