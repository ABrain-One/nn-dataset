import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = self._make_layer(64, 64, 2)
        self.block2 = self._make_layer(64, 128, 2, stride=2)
        self.block3 = self._make_layer(128, 256, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4
    assert shape[1] in {1, 3}
    assert isinstance(shape[2], int) and isinstance(shape[3], int)

def train_wrapper(net, prm, dataset):
    check_shape(dataset[0][0].shape)
    device = torch.device('cpu')
    net(in_shape=dataset[0][0].shape, out_shape=[10], prm=prm, device=device)
    net.train_setup(prm)

def generate_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    device = torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)
    return net

# The following code is generated and should not be modified.

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(net, prm):
    assert 'lr' in prm and isinstance(prm['lr'], (float, int))
    assert 'momentum' in prm and isinstance(prm['momentum'], (float, int))
    device = torch.device('cpu')
    net(in_shape=(3, 32, 32), out_shape=[10], prm=prm, device=device)
    net.train_setup(prm)
    assert len(net.optimizer.param_groups) == 1
    assert {'batch_size', 'device'}.issubset(net.optimizer.defaults.keys())
    assert net.optimizer.defaults['device'] == device

def learn(net, train_data):
    inputs, labels = next(iter(train_data))
    inputs, labels = inputs.to(net.device), labels.to(net.device)
    net.train()
    net.optimizer.zero_grad()
    outputs = net(inputs)
    loss = net.criteria[0](outputs, labels)
    assert isinstance(loss, torch.Tensor)
    loss.backward()
    assert any(p.grad is not None for p in net.parameters())
    net.optimizer.step()
    assert all(p.grad is None for p in net.parameters())

def generate_model(in_shape, out_shape, prm):
    assert len(in_shape) == 4 and in_shape[1] in {1, 3}
    assert isinstance(out_shape, list) and len(out_shape) == 1
    assert isinstance(prm, dict) and {'lr', 'momentum'}.issubset(prm.keys())

    net = Net(in_shape=in_shape, out_shape=out_shape, prm=prm, device=torch.device('cpu'))
    param_count = sum(p.numel() for p in net.parameters())
    assert param_count <= 500000
    return net