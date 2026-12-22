import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.blocks = nn.Sequential(
            Block(128, 128, stride=1),
            Block(128, 128, stride=1),
            Block(128, 128, stride=1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.avgpool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()


def prm_get_value_or_default(prm, key, default):
    return prm[key] if key in prm else default

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    net.device = device

def learn(net, train_data, prm):
    lr = prm_get_value_or_default(prm, 'lr', 0.01)
    momentum = prm_get_value_or_default(prm, 'momentum', 0.9)
    optimizer_kwargs = {'lr': lr, 'momentum': momentum}
    optimizer_class = torch.optim.SGD
    optimizer = optimizer_class(net.parameters(), **optimizer_kwargs)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    epochs = 1
    for epoch in range(epochs):
        net.train()
        for inputs, labels in train_data:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_shapes(prm):
    in_shape = (3, 32, 32)
    out_shape = (10,)
    net = Net(in_shape, out_shape, prm, torch.device('cpu'))
    inputs = torch.randn(1, *in_shape)
    net(inputs)

def get_network(in_shape, out_shape, prm):
    device = torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)
    learn_params = {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}
    train_setup(net, learn_params)
    return net

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_shapes(prm):
    in_shape = (3, 32, 32)
    out_shape = (10,)
    net = Net(in_shape, out_shape, prm, torch.device('cpu'))
    inputs = torch.randn(1, *in_shape)
    net(inputs)

def get_network(in_shape, out_shape, prm):
    device = torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)
    learn_params = {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}
    train_setup(net, learn_params)
    return net

def check_shapes(prm):
    in_shape = (3, 32, 32)
    out_shape = (10,)
    net = Net(in_shape, out_shape, prm, torch.device('cpu'))
    inputs = torch.randn(1, *in_shape)
    net(inputs)

def get_network(in_shape, out_shape, prm):
    device = torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)
    learn_params = {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}
    train_setup(net, learn_params)
    return net

def check_shapes(prm):
    in_shape = (3, 32, 32)
    out_shape = (10,)
    net = Net(in_shape, out_shape, prm, torch.device('cpu'))
    inputs = torch.randn(1, *in_shape)
    net(inputs)

def get_network(in_shape, out_shape, prm):
    device = torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)