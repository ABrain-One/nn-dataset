import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

def get_train_dataset(prm):
    # CIFAR10 dataset
    transform = nn.Sequential(
        nn.RandomCrop(32, padding=4),
        nn.RandomHorizontalFlip(),
        nn.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        nn.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    )
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=prm.get('batch_size', 64), shuffle=True, num_workers=2)

def get_eval_dataset(prm):
    # CIFAR10 dataset
    transform = nn.Sequential(
        nn.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    )
    dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=prm.get('batch_size', 64), shuffle=False, num_workers=2)

def prune_hyperparameters(prm):
    # Remove unused/unsupported hyperparameters
    for hp in ['batch_size', 'shuffle', 'num_workers', 'pin_memory', 'drop_last']:
        prm.pop(hp, None)
    return prm

def train_setup(prm):
    prm = prune_hyperparameters(prm)
    lr = prm.get('lr', 0.01)
    device = torch.device('cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    train_data = get_train_dataset(prm)
    return model, train_data, lr, device

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model(prm):
    prm = prune_hyperparameters(prm)
    lr = prm.get('lr', 0.01)
    device = torch.device('cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model_size = count_params(model)
    while model_size > 500000:
        prm['dropout'] = prm.get('dropout', 0.2)
        prm['dropout'] *= 0.99
        model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
        model_size = count_params(model)
    model.train_setup(prm)
    return model

def evaluate_model(model, prm, device):
    prm = prune_hyperparameters(prm)
    model.to(device)
    model.eval()
    eval_data = get_eval_dataset(prm)
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in eval_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_model(model, prm, device):
    prm = prune_hyperparameters(prm)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    train_data = get_train_dataset(prm)
    for epoch in range(10):
        model.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()