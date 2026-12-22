import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = self._make_layer(64, 64, 2)
        self.block2 = self._make_layer(64, 128, 2, stride=2)
        self.block3 = self._make_layer(128, 256, 2, stride=2)
        self.block4 = self._make_layer(256, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_hyperparameters_exist(hyperparameters, prm):
    for hp in hyperparameters:
        if hp not in prm:
            return False
    return True

def train_loop(model, dataloader, prm):
    model.train_setup(prm)
    for inputs, labels in dataloader:
        model.learn([(inputs, labels)])

def validate_dataset(dataset):
    for data in dataset:
        if len(data) != 2:
            raise ValueError('Dataset must return (inputs, labels) tuples.')
        inputs, labels = data
        if inputs.dim() != 4 or inputs.shape[1] not in [1, 3]:
            raise ValueError('Dataset inputs must be (B, H, W, C) or (B, C, H, W) tensors with C in {1, 3}.')
        if not inputs.is_floating_point():
            raise ValueError('Dataset inputs must be floating point.')
        if labels.dim() != 1:
            raise ValueError('Dataset labels must be 1D tensors.')

def create_train_dataset(dataset_path, prm):
    try:
        dataset = torch.load(dataset_path)
    except Exception as e:
        raise RuntimeError(f'Failed to load dataset: {e}')
    validate_dataset(dataset)
    return dataset

def create_model(in_shape, out_shape, prm):
    if not check_hyperparameters_exist(supported_hyperparameters(), prm):
        raise ValueError('Missing required hyperparameter(s).')
    return Net(in_shape, out_shape, prm, device=torch.device('cpu'))

def train_setup(model, prm):
    train_dataset = create_train_dataset('./data/train_dataset.pth', prm)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 32), shuffle=True)
    model.to(device)
    return train_dataloader

def train_setup(model, prm):
    train_dataloader = train_loop(model, create_train_dataset('./data/train_dataset.pth', prm), prm)
    return train_dataloader

def train(model, train_dataloader, prm):
    model.train()
    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train(model, train_dataloader, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    criterion = nn.CrossEntropyLoss().to(device)

    model.train()
    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def train(model, train_dataloader, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    criterion = nn.CrossEntropyLoss().to(device)

    model.train()
    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def train(model, train_dataloader, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    criterion