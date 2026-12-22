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
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape(prm):
    return [1, 3, 32, 32]

def get_train_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=prm.get('batch_size', 32),
        shuffle=True,
        num_workers=prm.get('num_workers', 2)
    )

def get_val_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=prm.get('batch_size', 32),
        shuffle=False,
        num_workers=prm.get('num_workers', 2)
    )

def create_datasets(prm):
    root = prm.get('data_root', '/tmp/data')
    train_set = torchvision.datasets.CIFAR10(root, train=True, download=True)
    valid_set = torchvision.datasets.CIFAR10(root, train=False, download=True)
    return train_set, valid_set

def make_train_transforms(prm):
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

def make_test_transforms(prm):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

def create_data_loaders(prm):
    train_set, valid_set = create_datasets(prm)
    train_set.transform = make_train_transforms(prm)
    valid_set.transform = make_test_transforms(prm)
    return get_train_data_loader(train_set, prm), get_val_data_loader(valid_set, prm)

def create_model(in_shape, out_shape, prm):
    model_size = sum(p.numel() for p in Net(in_shape, out_shape, prm, torch.device('cpu')).parameters())
    assert model_size <= 500000, 'Model size exceeds limit.'
    return Net(in_shape, out_shape, prm, torch.device('cpu'))

def train(model, data_loaders, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9)
    )
    for epoch in range(prm.get('epochs', 1)):
        for inputs, labels in data_loaders['train']:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        if epoch % prm.get('eval_freq', 1) == 0:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for inputs, labels in data_loaders['valid']:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
            accuracy = 100 * correct / total
            print(f'Epoch [{epoch+1}/{prm.get("epochs", 1)}], Accuracy: {accuracy:.2f}%')
            model.train()