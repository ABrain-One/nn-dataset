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
                nn.BatchNorm2d(out_channels)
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
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        in_channels = self.in_channels
        layers += [
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        self._last_channels = 128
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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

def get_flops(net, size=(32, 3, 32, 32)):
    from torchvision.models.utils import _log_api_usage_once
    _log_api_usage_once(net)
    input_data = torch.rand(size, device="cpu")
    flops = 0
    x = input_data
    for i, layer in enumerate(net):
        x = layer(x)
        if i == 0:
            flops += x.shape[1] * x.shape[2] * x.shape[3] * 3
        else:
            flops += x.shape[1] * x.shape[2] * x.shape[3] * x.shape[1]
    return flops

def get_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def check_ratio(prm, ratio=0.75):
    return prm.get('lr', 0.01) / 0.01 <= ratio

def train_epoch(net, train_data, device):
    net.train_setup(prm={})
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        net.learn((inputs, labels))

def train_setup(net, prm):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net.to(device)
    train_data = None
    if check_ratio(prm):
        train_data = torch.randn(32, 3, 32, 32)
    train_epoch(net, train_data, device)
    return net, prm

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_random_hyperparameters(budget=1.0):
    prm = {}
    if budget > 0.9:
        prm['lr'] = 0.01
    if budget > 0.8:
        prm['momentum'] = 0.9
    return prm

def get_best_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_best_model():
    prm = get_best_hyperparameters()
    in_shape = (3, 32, 32)
    out_shape = (10,)
    ratio = 1.0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    max_params = 500000
    max_flops = 200000000
    max_value = -1
    best_model = None

    for _ in range(100):
        ratio = torch.rand(1).item()
        budget = max(0, min(1.0, ratio * max_flops / 200000000 + ratio * max_flops / 200000000))
        prm = prm_random_hyperparameters(budget)
        net = Net(in_shape, out_shape, prm, device)
        flops = get_flops(net, size=(32, 3, 32, 32))
        params = get_params(net)
        value = flops * prm.get('lr', 0.01) / 200000000
        if value > max_value:
            max_value = value
            best_model = net

    best_model = train_setup(best_model, prm)[0]
    return best_model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_random_hyperparameters(budget=1.0):
    prm = {}
    if budget > 0.9:
        prm['lr'] = 0.01
    if budget > 0.8:
        prm['momentum'] = 0.9
    return prm

def get_best_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_best_model():
    prm = get_best_hyperparameters()