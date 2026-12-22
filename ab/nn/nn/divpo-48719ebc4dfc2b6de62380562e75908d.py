import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_valid_split(dataset, valid_size):
    train_size = len(dataset) - len(dataset) // 10
    indices = list(range(len(dataset)))
    train_indices, valid_indices = indices[:train_size], indices[train_size:]
    train_sampler = torch.utils.data.SubsetRandomSampler(train_indices)
    valid_sampler = torch.utils.data.SubsetRandomSampler(valid_indices)
    return torch.utils.data.DataLoader(dataset, sampler=train_sampler, batch_size=32, shuffle=False), \
           torch.utils.data.DataLoader(dataset, sampler=valid_sampler, batch_size=32, shuffle=False)

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    train_data, valid_data = train_valid_split(CIFAR10(root='./data', train=True, download=True), valid_size=5000)
    model.train_setup(prm)
    return model, train_data, valid_data

def get_model(in_shape, out_shape, prm):
    model, _, _ = train_setup(prm)
    return model.to(next(model.parameters()).device).eval()

def get_input_shape(dataset):
    return (3, 32, 32) if isinstance(dataset, tuple) else dataset.data[0].shape

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate_model(model, dataset, prm):
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss().to(device)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
    model.train()
    correct, total_loss = 0, 0.0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
    return total_loss / len(dataset), correct / len(dataset)

def generate_prm():
    return {'lr': 0.01, 'momentum': 0.9}

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def check_device(prm):
    return 'cuda' if prm.get('cuda', True) and torch.cuda.is_available() else 'cpu'

def validate_prm(prm):
    assert 'lr' in prm or 'momentum' in prm, 'Either lr or momentum must be provided'
    assert 0.001 <= get_learning_rate(prm) <= 0.1, 'Invalid lr value'
    assert 0.6 <= get_momentum(prm) <= 0.99, 'Invalid momentum value'
    return prm

class CIFAR10:
    def __init__(self, root, train, download):
        self.dataset = torchvision.datasets.CIFAR10(root, train, download)

    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)