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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_schdule(prm):
    return [
        {'epoch': 1, 'lr': prm['lr']},
        {'epoch': int(0.5 * prm['epochs']), 'lr': prm['lr'] * 0.1, 'momentum': 0.9},
        {'epoch': prm['epochs'], 'lr': prm['lr'] * 0.01, 'momentum': 0.8}
    ]

def get_train_transform():
    return nn.Sequential(
        nn.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        nn.ToTensor(),
        nn.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    )

def get_val_transform():
    return nn.Sequential(
        nn.Resize((32, 32)),
        nn.ToTensor(),
        nn.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    )

def compose_dataset(root, prm):
    transform = get_train_transform() if prm.get('train', True) else get_val_transform()
    dataset = torchvision.datasets.CIFAR10(root, train=prm.get('train', True), download=True, transform=transform)
    return dataset

def compose_dataloader(dataset, prm):
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=prm.get('batch_size', 128),
        shuffle=prm.get('train', True),
        num_workers=4,
        pin_memory=True
    )
    return dataloader

def train_setup(net, prm, device):
    net.train_setup(prm)
    train_dataset = compose_dataset(prm['root'], {'train': True, 'batch_size': 128, 'root': prm['root']})
    net.train_data = compose_dataloader(train_dataset, prm)
    val_dataset = compose_dataset(prm['root'], {'train': False, 'batch_size': 64, 'root': prm['root']})
    net.val_data = compose_dataloader(val_dataset, prm)
    net.optimizer = torch.optim.SGD(net.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    net.criteria = (nn.CrossEntropyLoss().to(device),)
    net.device = device

def train_epoch(net, prm):
    net.train()
    for inputs, labels in net.train_data:
        inputs, labels = inputs.to(net.device), labels.to(net.device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3)
        net.optimizer.step()
    return loss.item()

def validate_model(net):
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in net.val_data:
            inputs, labels = inputs.to(net.device), labels.to(net.device)
            outputs = net(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def learn(net, prm):
    train_setup(net, prm, torch.device('cpu'))
    for epoch in range(prm['epochs']):
        loss = train_epoch(net, prm)
        accuracy = validate_model(net)
        print(f'Epoch [{epoch + 1}/{prm["epochs"]}] loss: {loss:.4f} accuracy: {accuracy:.4f}')
    return net

def analyze_dataset(dataset):
    _, counts = torch.unique(dataset.targets, return_counts=True)
    return counts.min(), counts.max()

def target_classes(dataset):
    return torch.unique(dataset.targets).tolist()

def internal_build_dataset(prm):
    dataset_class = torchvision.datasets.CIFAR10
    root = prm.get('root', '.')
    download = True if not os.path.exists(root + '/CIFAR10') else False
    dataset = dataset_class(root, train=True, download=download)
    return