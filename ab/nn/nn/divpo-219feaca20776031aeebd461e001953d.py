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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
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
        x = torch.flatten(x, 1)
        return self.classifier(x)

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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def get_volume(shape):
    return int(torch.prod(torch.tensor(shape)))

def is_tiny_model(model):
    return get_volume(model.classifier.weight.shape) < 10000

def train_for_one_epoch(model, criterion, train_dl, optimizer, device):
    model.train()
    for inputs, labels in train_dl:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def train_one_cycle(model, prm, train_dl, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'], weight_decay=prm.get('weight_decay', 0))
    model.to(device)
    for epoch in range(10):
        train_for_one_epoch(model, criterion, train_dl, optimizer, device)
    return model

def get_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        **prm
    }
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    if not is_tiny_model(model):
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(
                get_volume(model.avgpool.output_size),
                out_shape[0]
            )
        )
    train_one_cycle(model, prm, None, device)
    return model

def fetch_dataset():
    class DummyDataset:
        def __init__(self, train):
            self.train = train
        def __len__(self):
            return 100
        def __getitem__(self, idx):
            return torch.rand(3, 32, 32), torch.randint(0, 10, (1,))
    return DummyDataset(True), DummyDataset(False)

def train_setup(model, prm):
    device = torch.device('cpu')
    train_data, val_data = fetch_dataset()
    model.train_setup(prm)
    model.learn(train_data)

def validate_model(model, prm):
    device = torch.device('cpu')
    train_data, val_data = fetch_dataset()
    model.to(device)
    model.criteria = (nn.CrossEntropyLoss().to(device),)
    model.optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    model.learn(val_data)
    return model

def get_best_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **prm
    }
    model = get_model(in_shape, out_shape, prm)
    validate_model(model, prm)
    return model