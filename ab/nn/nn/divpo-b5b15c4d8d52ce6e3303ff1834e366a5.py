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
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc1 = nn.Linear(128 * 6 * 6, 1024)
        self.bn_fc1 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, num_classes)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None

        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = nn.functional.relu(x)
        x = self.pool(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = nn.functional.relu(x)
        x = self.pool(x)

        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = nn.functional.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shapes(in_shape, out_shape, prm):
    return True

def get_gradient_shape(in_shape, out_shape, prm):
    return [1, 0, 0, 0]

def get_value_shape(in_shape, out_shape, prm):
    return [1, 0, 0, 0]

def get_value_dtype():
    return torch.float32

def get_device(in_shape, out_shape, prm):
    return torch.device('cpu')

def get_module_value(in_shape, out_shape, prm):
    return torch.nn.Parameter(torch.randn(1, 10))

def get_module(in_shape, out_shape, prm):
    return nn.ReLU()

def get_hyperparameters(in_shape, out_shape, prm):
    return {'lr': 0.01, 'momentum': 0.9}

def get_hyperparameters_with_decay(in_shape, out_shape, prm):
    prm = get_hyperparameters(in_shape, out_shape, prm)
    prm['weight_decay'] = 0.0005
    return prm

def get_dropout_hyperparameters(in_shape, out_shape, prm):
    return get_hyperparameters(in_shape, out_shape, prm)

def get_dropout_hyperparameters_with_decay(in_shape, out_shape, prm):
    return get_hyperparameters_with_decay(in_shape, out_shape, prm)

def train_setup(net, prm):
    device = get_device(None, None, prm)
    net.train_setup(prm)
    net.to(device)

def train_data(batch_size):
    return torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                     transform=torchvision.transforms.Compose([
                                         torchvision.transforms.ToTensor(),
                                         torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                                     ])),
        batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

def test_data(batch_size):
    return torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                     transform=torchvision.transforms.Compose([
                                         torchvision.transforms.ToTensor(),
                                         torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                                     ])),
        batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

def get_model(in_shape, out_shape, prm):
    return Net(in_shape, out_shape, prm, device=torch.device('cpu'))

def get_value():
    return torch.randn(1, 10)

def get_module():
    return nn.ReLU()

def get_hyperparameters(in_shape, out_shape, prm):
    return {'lr': 0.01, 'momentum': 0.9}

def get_dropout_hyperparameters(in_shape, out_shape, prm):
    return get_hyperparameters(in_shape, out_shape, prm)

def get_hyperparameters_with_decay(in_shape, out_shape, prm):
    return {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}

def get_dropout_hyperparameters_with_decay(in_shape, out_shape, prm):
    return {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.2, 'weight_decay': 0.0005}

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    net.to(device)
    return net

def learn(net, prm):
    train_data_loader = train_data(batch_size=1)
    net.learn(train_data_loader)
    return net

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def count_params_after_dropout(net, prm):
    return count