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
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = nn.functional.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = nn.functional.relu(x)
        x = self.pool3(x)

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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_complexity(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_transform(image_size):
    return nn.Sequential(
        nn.Pad(padding=2, fill=4),
        nn.RandomErasing(p=0.1),
        nn.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
        nn.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    )

def get_data_loaders(prm):
    cifar_train = torchvision.datasets.CIFAR10(
        root='.', train=True, download=True, transform=train_transform(32)
    )
    train_sampler = torch.utils.data.DistributedSampler(cifar_train, num_replicas=prm.world_size, rank=prm.rank, shuffle=True)
    train_loader = torch.utils.data.DataLoader(cifar_train, batch_size=prm.get('batch_size', 32) // prm.world_size, sampler=train_sampler, num_workers=4, pin_memory=True, drop_last=True)

    cifar_val = torchvision.datasets.CIFAR10(
        root='.', train=False, download=True, transform=nn.Sequential(
            nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        )
    )
    val_sampler = torch.utils.data.DistributedSampler(cifar_val, num_replicas=prm.world_size, rank=prm.rank, shuffle=False)
    val_loader = torch.utils.data.DataLoader(cifar_val, batch_size=prm.get('batch_size', 32) // prm.world_size, sampler=val_sampler, num_workers=4, pin_memory=True)
    return train_loader, val_loader

def ensure_proper_hyperparameter_handling(model, prm):
    assert 'lr' in prm, "Missing 'lr' in hyperparameters"
    assert 'momentum' in prm, "Missing 'momentum' in hyperparameters"
    assert 'batch_size' not in prm, "Unexpected 'batch_size' in hyperparameters"

def generate_unique_name():
    return 'EdgeNet_CIFAR10'

def get_learning_rate(model):
    return model.criteria[0].parameters()

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['batch_size'] = 32  # Ensure the batch size is set
    ensure_proper_hyperparameter_handling(model, prm)
    return model

def get_edge_compatibility(model):
    return sum(p.numel() for p in model.parameters()) <= 500000

def get_name(model):
    return generate_unique_name()

def get_complexity(model):
    return model.get_complexity()

def train_setup(model, prm):
    model.train_setup(prm)

def train(model, train_data, prm):
    model.train()
    for inputs, labels in train_data:
        inputs = inputs.to(model.device)
        labels = labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def get_eval_data_loaders(prm):
    return get_data_loaders(prm)

def validate(model, val_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(model.device)
            labels = labels.to(model.device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def evaluate(model, val_loader):
    accuracy = validate(model, val_loader)