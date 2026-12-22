import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = int(out_shape[0])
        self.stem = self._make_layers([
            Block(self.in_channels, 64, stride=1),
            Block(64, 64, stride=1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=1),
            Block(128, 128, stride=1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, stride=1),
            Block(256, 256, stride=1),
            nn.MaxPool2d(2, 2),
            Block(256, 512, stride=1),
            Block(512, 512, stride=1),
            nn.MaxPool2d(2, 2),
        ])
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_layers(self, cfg):
        layers = []
        in_channels = 64
        for x in cfg:
            if isinstance(x, Block):
                layers += [x]
                in_channels = x.conv1.out_channels
            elif isinstance(x, nn.MaxPool2d):
                layers += [x]
            elif isinstance(x, nn.Linear):
                layers += [x]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

parameters = {
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 0.0005,
    'dropout': 0.2
}

def train_setup(net, prm):
    net.train_setup(prm)
    return net.optimizer

def learn(net, train_data):
    net.learn(train_data)
    return net

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay', 'dropout'}

def compute_size(module, input_size):
    batch_size = input_size[0]
    inputs = torch.rand(input_size).to(next(module.parameters()).device)
    output = module(inputs)
    return [o.numel() for o in [inputs, output] ] + [np.prod(output.shape)]

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else int(in_shape[0])
        self.num_classes = int(out_shape[0])
        self.features = self._make_layers([
            Block(self.in_channels, 64, stride=1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, stride=1),
            nn.MaxPool2d(2, 2),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            Block(256, 512, stride=1),
            nn.MaxPool2d(2, 2),
        ])
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_layers(self, cfg):
        layers = []
        in_channels = self.in_channels
        for x in cfg:
            if isinstance(x, Block):
                layers += [x]
                in_channels = x.conv1.out_channels
            elif isinstance(x, nn.MaxPool2d):
                layers += [x]
            elif isinstance(x, nn.Dropout):
                layers += [x]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to_device(self, device):
        self.device = device
        self.to(device)

    def get_loss(self):
        return self.criteria[0]

    def get_optimizer(self, prm):
        self.train_setup(prm)
        return self.optimizer

    def get_input_size(self):
        return (self.in_channels, 32, 32)

    def get_regularization_term(self, prm):
        if 'weight_decay' in prm:
            return prm['weight_decay'] * sum(p.pow(2).sum() for p in self.parameters() if p.requires_grad)
        return 0