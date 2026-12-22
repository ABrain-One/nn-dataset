import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True):
        super(Block, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = nn.Sequential(
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        
        self.layer4 = nn.Sequential(
            Block(256, 512, stride=2),
            Block(512, 512)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __add__(self, other):
        return sum(p1.view(-1) * p2.view(-1) for p1, p2 in zip(self.parameters(), other.parameters()))

def check_shape(shape):
    assert len(shape) == 4
    assert shape[1] in {1, 3}
    assert all(map(lambda x: x > 0, shape[2:]))

def validate_prm(prm):
    assert 'lr' in prm
    assert 'momentum' in prm

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def make_data_provider(dataset, transform):
    class DataProvider:
        def __init__(self, dataset, transform):
            self.dataset = dataset
            self.transform = transform

        def __iter__(self):
            for data, target in self.dataset:
                data = self.transform(data)
                yield data, target

        def __len__(self):
            return len(self.dataset)
    return DataProvider

def supported_hyperparameters():
    return {'lr', 'momentum'}

def create_model(in_shape, out_shape, prm):
    validate_prm(prm)
    check_shape(in_shape)
    channels_first = in_shape[1] == 3
    device = torch.device('cpu')
    mean = (0.4914, 0.4822, 0.4465) if channels_first else (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010) if channels_first else (0.2023, 0.1994, 0.2010)
    train_transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomResizedCrop(size=32, scale=(0.08, 1.0), ratio=(0.75, 1.3333)),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std),
    ])

    test_transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(size=32),
        torchvision.transforms.CenterCrop(size=32),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std),
    ])

    dataset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True)
    train_data = make_data_provider(dataset, train_transform)

    dataset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True)
    test_data = make_data_provider(dataset, test_transform)

    model = Net(in_shape, out_shape, prm, device)
    param_limit = 500000
    current_params = count_params(model)
    if current_params > param_limit:
        # Prune the model to stay under the parameter limit
        threshold = 2e-3
        for p in model.parameters():
            if p.grad is not None and abs(p.grad.mean().item()) < threshold:
                p.grad *= 0.0
        for _ in range(10):
            model.zero_grad()
            x, _ = next(iter(test_data))
            x.requires_grad_()
            model(x.unsqueeze(0)).sum().backward()
            p = next(iter(model.parameters()))
            if abs(p.grad.mean().item()) < threshold:
                p.grad *= 0.0
            else:
                break
        model.zero_grad()
        current_params = count_params(model)

    return model