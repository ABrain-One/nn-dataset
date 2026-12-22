import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv1 = self._make_layer(64, 64, stride=1, num_layers=2)
        self.conv2 = self._make_layer(64, 128, stride=2, num_layers=2)
        self.conv3 = self._make_layer(128, 256, stride=2, num_layers=2)
        self.conv4 = self._make_layer(256, 512, stride=2, num_layers=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, stride, num_layers):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, num_layers):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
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
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def check_shape(prm):
    return 'in_shape' in prm and isinstance(prm['in_shape'], (list, tuple)) and len(prm['in_shape']) in [3, 4]

def validate_prm(prm):
    if 'batch_size' in prm:
        assert isinstance(prm['batch_size'], int), 'batch_size must be int'
    if 'epochs' in prm:
        assert isinstance(prm['epochs'], int), 'epochs must be int'
    if 'lr' in prm or 'momentum' in prm or 'weight_decay' in prm:
        assert check_shape(prm), 'must have in_shape of length 3 or 4 to include learning rate parameters'
    return prm

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_val_split(dataset):
    train_len = int(len(dataset) * 0.8)
    val_len = len(dataset) - train_len
    return torch.utils.data.random_split(dataset, [train_len, val_len])

def create_dataset(prm):
    if 'cifar10' in prm['dataset']:
        trans = torchvision.transforms.Compose([
            torchvision.transforms.RandomCrop(32, padding=4),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=trans)
        prm['in_shape'] = [3, 32, 32]
    else:
        raise ValueError('Dataset must be cifar10')
    return train_val_split(dataset), prm

def create_model(prm):
    prm = validate_prm(prm)
    if prm['dataset'] != 'cifar10':
        raise ValueError('Dataset must be cifar10')
    prm['out_shape'] = [[10], [10]]
    model = Net(prm['in_shape'], prm['out_shape'][0], prm, DEVICE)
    model.check_shape = lambda x: x.shape[1] == 3
    model.summary = lambda: 'aaa'
    model.to(DEVICE)
    assert count_params(model) <= 500000, 'Total parameter count must be less than or equal to 500000'
    return model

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
def learn(model: nn.Module, dataset, prm):
    dataset = create_dataset(prm)[0]
    model.train()
    model.learn(dataset)