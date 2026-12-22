import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_valid_size(prm):
    return prm.get('train_size', 40000), prm.get('valid_size', 10000)

def learn_rate(prm):
    return prm.get('lr', 0.01)

def get_transform(res, apply_color):
    return nn.Sequential(
        nn.RandomResizedCrop(res, scale=(0.75, 1.0), antialias=True),
        nn.RandomApply(nn.ModuleList([
            nn.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        ]), p=0.8),
        nn.RandomGrayscale(p=0.2 if apply_color else 0.0),
        nn.ToTensor(),
        nn.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    )

def target_device(prm):
    return torch.device('cuda:0' if torch.cuda.is_available() and prm.get('cuda', True) else 'cpu')

def train_dataset(prm):
    res = 32 if prm.get('small_model', False) else 36
    return torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True,
        transform=get_transform(res, apply_color=True))

def valid_dataset(prm):
    return torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True,
        transform=get_transform(32, apply_color=False))

def build_model(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, target_device(prm))
    total_params = net.count_params()
    assert total_params <= 500000, f"Total parameter count {total_params} exceeds limit of 500k."
    return net

def run(prm):
    in_shape = (3, 32, 32)  # channels-first C x H x W
    out_shape = (10,)
    net = build_model(in_shape, out_shape, prm)

    train_data = DataLoader(
        train_dataset(prm), batch_size=prm.get('batch_size', 128),
        shuffle=True, num_workers=2, pin_memory=True)
    valid_data = DataLoader(
        valid_dataset(prm), batch_size=prm.get('batch_size', 128),
        shuffle=False, num_workers=2, pin_memory=True)

    net.train_setup(prm)
    for epoch in range(prm.get('epochs', 1)):
        net.learn(train_data)
        valid_acc = validate(net, valid_data, target_device(prm))
        print(f'Epoch {epoch + 1}/{prm.get("epochs", 1)}, Valid Acc: {valid_acc:.4f}')

    return net.criteria[0].state_dict()