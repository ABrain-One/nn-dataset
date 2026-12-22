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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate(model, train_data, val_data, prm):
    model.train_setup(prm)
    epochs = 1
    for epoch in range(epochs):
        model.learn(train_data)
        with torch.no_grad():
            correct = 0
            total = 0
            for images, labels in val_data:
                images, labels = images.to(model.device), labels.to(model.device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            print(f'Epoch {epoch+1}/{epochs} - Val Accuracy: {100 * correct / total:.2f}%')
    return model

def analyze_dataset(train_data):
    images, labels = next(iter(train_data))
    print(f'Image shape: {images.shape}')
    print(f'Label tensor shape: {labels.shape}')
    print(f'Dataset size: {len(train_data.dataset)}')

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def check_gradient_clipping(model, prm):
    max_norm = prm.get('clip_grad_max_norm', 1.0)
    for params in model.parameters():
        if params.requires_grad:
            assert torch.nn.utils.clip_grad_norm_(params, max_norm) is not None, "Gradient clipping applied"

def generate_random_shape():
    return (int(100 * 1e3),)  # Example shape that fits under the limit

def generate_random_hyperparameters(prm):
    return {
        'lr': torch.tensor(prm.get('lr_range', [0.001, 0.1])).uniform_().item(),
        'momentum': torch.tensor(prm.get('momentum_range', [0.8, 0.999])).uniform_().item(),
        'weight_decay': torch.tensor(prm.get('weight_decay_range', [0.0001, 0.01])).uniform_().item()
    }

def create_data_loaders(batch_size):
    transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    val_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor())
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader

def get_next_hyperparameters(prev_prm):
    if not prev_prm:
        return {'lr': 0.01, 'momentum': 0.9}
    new_lr = prev_prm.get('lr', 0.01) * 0.99
    new_momentum = prev_prm.get('momentum', 0.9) * 0.99
    return {'lr': new_lr, 'momentum': new_momentum}

def compute_approx_macs(block):
    in_channels, out_channels, kernel_size = block.conv[0].in_channels, block.conv[0].out_channels, block.conv[0].kernel_size
    weights = block.conv[0].weight.view(in_channels, out_channels, -1)
    ops = weights.numel() * (in_channels + 1) * kernel_size
    return ops

def compute_total_macs(model, in_shape):
    total