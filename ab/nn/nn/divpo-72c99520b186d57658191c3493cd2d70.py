import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = Block(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.layer1 = Block(32, 32, kernel_size=3, stride=1, padding=1)
        self.layer2 = Block(32, 64, kernel_size=3, stride=2, padding=1)
        self.layer3 = Block(64, 128, kernel_size=3, stride=2, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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
            self.optimizer.step()


def check_model_size(model):
    model_size = 0
    for param in model.parameters():
        model_size += param.nelement()
    return model_size

def train_one_epoch(model, criterion, optimizer, data_loader, device):
    model.train()
    for images, target in data_loader:
        images, target = images.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

def train_and_check_size(model, criterion, optimizer, data_loader, device, max_size):
    model_size = check_model_size(model)
    if model_size <= max_size:
        train_one_epoch(model, criterion, optimizer, data_loader, device)
        return check_model_size(model)
    else:
        return model_size

def prm_get(prm, key, default):
    return prm.get(key, default)

def train_and_check_size_with_prm(model, prm, device, max_size, in_shape):
    lr = prm_get(prm, 'lr', 0.01)
    momentum = prm_get(prm, 'momentum', 0.9)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    data_loader = torch.utils.data.DataLoader(torch.randn(16, *in_shape[1:]), batch_size=16)
    return train_and_check_size(model, criterion, optimizer, data_loader, device, max_size)

def get_best_hyperparams(trial, prm):
    lr = trial.suggest_float('lr', 1e-3, 1e-1)
    momentum = trial.suggest_float('momentum', 0.5, 0.99)
    prm['lr'] = lr
    prm['momentum'] = momentum
    return prm

def train(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Net(in_shape, out_shape, prm, device)
    prm = get_best_hyperparams(trial, prm)
    max_size = 500000
    train_size = train_and_check_size_with_prm(net, prm, device, max_size, in_shape)
    return train_size

def best_hyperparams():
    return {'lr': 0.01, 'momentum': 0.9}

def train_loop_hook(trial, net, train_size, in_shape, out_shape):
    if trial.number == 0:
        prm = best_hyperparams()
    else:
        prm = trial.params
    prm.update(trial.suggest_categorical('opt', ['sgd', 'adam']))
    prm.update(trial.suggest_categorical('lr_decay', [True, False]))
    if prm['lr_decay']:
        prm.update(trial.suggest_float('lr_decay_factor', 0.95, 0.99))
    if prm['opt'] == 'adam':
        prm.update(trial.suggest_float('adam_weight_decay', 0.0, 0.01))
    prm.update({'momentum': trial.suggest_float('momentum', 0.5, 0.99)})
    new_size = train(in_shape, out_shape, prm)
    if new_size > train_size:
        return True, prm
    else:
        return False, prm