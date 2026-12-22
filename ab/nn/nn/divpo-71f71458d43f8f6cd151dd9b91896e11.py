import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def learn_rate(prm):
    return prm.get('lr', 0.01)

def momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_setup(net, prm):
    device = get_device()
    net.train_setup(prm)
    net.to(device)
    return net

def count_params(net):
    return net.count_parameters()

def learn(net, train_data):
    device = get_device()
    net.learn(train_data)
    return net

def get_net(in_shape, out_shape, prm):
    device = get_device()
    net = Net(in_shape, out_shape, prm, device)
    net.to(device)
    return net

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model_info(net):
    return {
        'name': 'CIFARNet',
        'params': net.count_parameters(),
        'hyperparameters': get_hyperparameters(),
        'dropout': get_dropout(net.classifier[0].dropout)
    }

def get_model(in_shape, out_shape, prm):
    net = get_net(in_shape, out_shape, prm)
    net.train_setup(prm)
    return net

def count_params(net):
    return net.count_parameters()

def train_setup(net, prm):
    device = get_device()
    net.train_setup(prm)
    net.to(device)
    return net

def learn(net, train_data):
    device = get_device()
    net.learn(train_data)
    return net

def get_net(in_shape, out_shape, prm):
    device = get_device()
    net = Net(in_shape, out_shape, prm, device)
    net.to(device)
    return net

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model_info(net):
    return {
        'name': 'CIFARNet',
        'params': net.count_parameters(),
        'hyperparameters': get_hyperparameters(),
        'dropout': get_dropout(net.classifier[0].dropout)
    }

def get_model(in_shape, out_shape, prm):
    net = get_net(in_shape, out_shape, prm)
    net.train_setup(prm)
    return net

def count_params(net):
    return net.count_parameters()

def train_setup(net, prm):
    device = get_device()
    net.train_setup(prm)
    net.to(device)
    return net

def learn(net, train_data):
    device = get_device()
    net.learn(train_data)
    return net

def get_net(in_shape, out_shape, prm):
    device = get_device()
    net = Net(in_shape, out_shape, prm, device)
    net.to(device)
    return net

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model_info(net):
    return {
        'name': 'CIFARNet',
        'params': net.count_parameters(),
        'hyperparameters': get_hyperparameters(),
        'dropout': get_dropout(net.classifier[0].dropout)
    }

def get_model(in_shape, out_shape, prm):
    net = get_net(in_shape, out_shape, prm)
    net.train_setup(prm)
    return net

def count_params(net):
    return net.count_parameters()

def train_setup(net, prm):
    device = get_device()
    net.train_setup(prm)
    net.to(device)
    return net

def learn(net, train_data):
    device = get_device()
    net.learn(train_data)
    return net

def get_net(in_shape, out_shape, prm):
    device = get_device()
    net = Net(in_shape, out_shape, prm, device)
    net.to(device)
    return net

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model_info(net):
    return {
        'name': 'CIFARNet',
        'params': net.count_parameters(),
        'hyperparameters': get_hyperparameters(),
        'dropout': get_dropout(net.classifier[0].dropout)
    }

def get_model(in_shape, out_shape, prm):
    net