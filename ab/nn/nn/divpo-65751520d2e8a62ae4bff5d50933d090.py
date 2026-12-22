import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 64, stride=1)
        self.layer2 = Block(64, 128, stride=2)
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=1),
            Block(256, 256, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, stride=1),
            Block(512, 512, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self._set_dtype_and_device(prm)

    def _set_dtype_and_device(self, prm):
        dtype = prm.get('dtype', torch.float32)
        self.to(dtype=dtype)
        self.to(self.device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(params={sum(p.numel() for p in self.parameters() if p.requires_grad)})'

def check_shape(shape):
    assert len(shape) in (1, 4)
    return shape

def validate_input(prm):
    assert 'lr' in prm, 'require lr'
    assert 'momentum' in prm, 'require momentum'
    assert isinstance(prm['lr'], (int, float)), 'lr must be a number'
    assert isinstance(prm['momentum'], (int, float)), 'momentum must be a number'

def parse_config(input_shape, prm):
    validate_input(prm)
    return {'in_shape': check_shape(input_shape), 'prm': prm}

def generate_model(in_shape, out_shape, prm):
    config = parse_config(in_shape, prm)
    net = Net(config['in_shape'], out_shape, config['prm'], device)
    net.learn = net.learn
    return net