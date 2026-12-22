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
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def get_best_hyperparams(trial):
    lr = trial.suggest_categorical('lr', [0.01, 0.001, 0.0001])
    momentum = trial.suggest_categorical('momentum', [0.9, 0.99])
    weight_decay = trial.suggest_categorical('weight_decay', [0.0005, 0.001, 0.005])
    return {'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay}

def train_setup(prm):
    net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    return net

def learn(train_data, net):
    net.learn(train_data)
    return net

def prm_to_hyperparams(prm):
    return {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_supported(hp):
    return all(hp.get(k, None) for k in supported_hyperparameters())

def get_hyperparams(trial, prm):
    if not trial:
        return {'lr': 0.01, 'momentum': 0.9}
    hp = prm.get('hyperparameters', None)
    if not hp:
        return {'lr': 0.01, 'momentum': 0.9}
    if check_supported(hp):
        return hp
    return prm_to_hyperparams(hp)

def build_model(in_shape, out_shape, prm=None):
    hp = get_hyperparams(None, prm)
    prm = prm or {}
    prm['hyperparameters'] = hp
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return net

# Example model instantiation (for testing)
in_shape = (3, 32, 32)
out_shape = (10,)
prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}
net = build_model(in_shape, out_shape, prm)
assert isinstance(net, Net)
assert net.conv1.in_channels == 3
assert net.classifier[1].in_features == 128 * 6 * 6
assert net.classifier[-1].out_features == out_shape[0]
assert len(list(net.parameters())) > 0