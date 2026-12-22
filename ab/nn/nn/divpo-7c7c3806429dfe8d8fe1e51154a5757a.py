import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(32, 64, stride=1),
            Block(64, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            Block(64, 128, stride=1),
            Block(128, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=1),
            Block(256, 256, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, stride=1),
            Block(512, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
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


def check_accuracy(loader, model, device="cuda"):
    num_correct = 0
    num_samples = 0
    model = model
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)

    model.train()
    return num_correct.float() / num_samples


def train_epoch(model, dataloader, loss_fn, optimizer, device):
    model.train()
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = loss_fn(output, target)
        loss.backward()
        optimizer.step()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_setup(model, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
    )
    return device, criterion, optimizer


def learn(model, train_data, device, criterion, optimizer):
    model.train()
    for inputs, labels in train_data:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()


def supported_hyperparameters():
    return {'lr', 'momentum'}


def prm_to_args(prm):
    args = {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}
    return args


def get_dataset(name, data_path):
    if name == 'CIFAR10':
        transform = nn.Sequential(
            nn.RandomHorizontalFlip(),
            nn.RandomCrop(32, padding=4),
            nn.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
            nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.247, 0.243, 0.261])
        )
        dataset = torchvision.datasets.CIFAR10(root=data_path, download=True, transform=transform)
        return dataset
    else:
        raise ValueError(f"Dataset {name} not supported")


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_train_transform():
    return nn.Sequential(
        nn.RandomHorizontalFlip(),
        nn.RandomCrop(32, padding=4),
        nn.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.247, 0.243, 0.261])
    )


def get_train_data(dataset, prm, device):
    train_transform = get_train_transform()
    train_data = torch.utils.data.DataLoader(
        dataset,
        batch_size=prm.get('batch_size', 64),
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        collate_fn=lambda x: (torch.stack([train_transform(img) for img, label in x]),
                              torch.stack([label for img, label in x]))
    )
    return train_data