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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2)
        self.layer3 = self._make_layer(128, 256, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(256 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks):
        layers = [Block(in_channels, out_channels)]
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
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
            self.optimizer.step()

def get_mixed_precision_config():
    return {
        'optimizer_config': {
            'opt': 'SGD',
            'lr': 0.01,
            'momentum': 0.9,
            'weight_decay': 5e-4
        },
        'loss_config': {'loss': 'CrossEntropyLoss'},
        'model_config': {'num_classes': 10},
        'dataset_config': {
            'dataset_path': './data/cifar10',
            'train_transform': nn.Sequential(
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                )
            ),
            'test_transform': transforms.Sequential(
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                )
            )
        },
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

def train_setup(net, prm):
    device = get_mixed_precision_config()['device']
    net.train_setup(prm)
    net.to(device)
    net.criteria[0].to(device)
    optimizer = torch.optim.SGD(
        net.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
        weight_decay=prm.get('weight_decay', 5e-4)
    )
    return net, optimizer, device

def learn(net, train_data, prm):
    device = get_mixed_precision_config()['device']
    net, optimizer, device = train_setup(net, prm)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        optimizer.step()
    return net

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_args(prm):
    args = {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}
    if 'weight_decay' in prm:
        args['weight_decay'] = prm.get('weight_decay', 5e-4)
    return args

def get_model(in_shape, out_shape, prm):
    prm = prm_to_args(prm)
    args = {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}
    if 'weight_decay' in prm:
        args['weight_decay'] = prm.get('weight_decay', 5e-4)
    model = Net(in_shape, out_shape, args, 'cuda' if torch.cuda.is_available() else 'cpu')
    model.learn = lambda train_data: learn(model, train_data, prm)
    return model

def check_shape_and_dtype(x):
    assert x.dtype == torch.float32
    assert x.dim() == 2
    assert x.size(1) in {2048, 3072, 4096}

def conv_bn(in_channels, out_channels, kernel_size=3, padding=1, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )