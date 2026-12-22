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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def _make_layer(self, inplanes, planes, blocks, stride):
        layers = []
        layers.append(Block(inplanes, planes, stride))
        for i in range(1, blocks):
            layers.append(Block(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def check_shape(shape):
    assert len(shape) == 4
    assert shape[1] in {3, 64, 128}
    assert shape[2] in {32, 36, 38}
    assert shape[3] in {32, 36, 38}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_shape(prm):
    return [
        [3, 32, 32],
        [64, 36, 36],
        [128, 38, 38]
    ]

def learn(net, train_data):
    device = torch.device('cuda')
    net.train_setup(prm={
        'lr': 0.01,
        'momentum': 0.9
    })
    net.to(device)
    train_data = list(train_data)
    for epoch in range(10):
        for inputs, labels in train_data:
            inputs = inputs.to(device)
            labels = labels.to(device)
            net.optimizer.zero_grad()
            outputs = net(inputs)
            loss = net.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1)
            net.optimizer.step()

def create_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    in_channels = in_shape[1]
    assert in_channels in {3, 64, 128}
    device = torch.device('cuda')
    model = Net(
        in_shape,
        out_shape,
        prm,
        device
    )
    train_data = torch.randn(10, *in_shape)
    train_data = [(x.to(device), torch.randint(0, 10, (10,))) for x in train_data]
    learn(model, train_data)
    return model