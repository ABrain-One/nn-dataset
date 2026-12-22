import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes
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
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_transform(image_size):
    return nn.Sequential(
        nn.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        nn.ToTensor(),
        nn.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    )

def get_dataset(prm, data_dir):
    return torchvision.datasets.CIFAR10(
        data_dir,
        train=True if 'train' in prm else False,
        download=True,
        transform=train_transform(32) if 'train' in prm else nn.Sequential(
            nn.Resize(32),
            nn.ToTensor(),
            nn.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        )
    )

def train_dataloader(prm, dataset):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=prm.get('batch_size', 64),
        shuffle=True,
        num_workers=4
    )

def evaluate(model, val_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_epoch(model, train_loader, device, prm):
    model.train()
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        model.optimizer.step()

def train(model, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_dataset = get_dataset(prm, data_dir='./data')
    train_loader = train_dataloader(prm, train_dataset)
    for epoch in range(prm.get('epochs', 2)):
        train_epoch(model, train_loader, device, prm)
        val_dataset = get_dataset(prm, data_dir='./data')
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)
        val_accuracy = evaluate(model, val_loader, device)
        print(f'Epoch {epoch + 1}, Validation Accuracy: {val_accuracy}')
    return model

def project_config():
    return {
        'command': 'train.py --epochs 2 --batch_size 64',
        'git_branch': 'main',
        'git_commit': '493b756d8ca3997b98e1075a8108d62601e89926',
        'dataset': 'CIFAR10',
        'project_name': 'EdgeFriendlyCIFAR10',
        'runs_count': 3,
        'skip_training': True,
        'master_port': 11300,
        'hyperparameters': {
            'lr': 0.01,
            'momentum': 0.9,
            'weight_decay': 0.0005,
            'epochs': 2,
            'batch_size': 64
        }
    }

def create_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(in_shape, out_shape, prm, device)
    prm['model_size'] = model.count_params()
    if 'model_size' in prm and prm['model_size'] > 500000:
        raise ValueError(f"Model size exceeds limit: {model.count_params()} params")
    return train(model, prm)