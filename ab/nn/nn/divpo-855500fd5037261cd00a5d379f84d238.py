import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden input shape guide
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=prm.get('dropout', 0.2))
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = self.make_layer(32, 32, 2, 1)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout2 = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Linear(32 * 6 * 6, self.num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.dropout1(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.maxpool(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout2(out)
        out = self.classifier(out)
        return out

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out

def check_shape(prm):
    return [3, 32, 32]

def get_train_data_loader(device, prm):
    import torchvision.transforms as transforms
    import torchvision.datasets as datasets

    # Use data augmentations that are likely given at training time
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    train_dataset = datasets.CIFAR10(root='.', train=True, download=True, transform=train_transform)

    # Batch shape (B, 3, 32, 32) to align with expected (batch, channels, height, width)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 128), shuffle=True,
                                               pin_memory=True, num_workers=2)
    return train_loader

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate(model, device, prm):
    prm = prm or {}
    in_shape = [3, 32, 32]
    out_shape = [[10, 1, 1]]
    model.to(device)
    net = Net(in_shape, out_shape, prm, device)
    total_params = count_params(net)
    assert total_params <= 500000, f"Total parameter count ({total_params}) exceeds limit of 500K"
    train_loader = get_train_data_loader(device, prm)
    net.train_setup(prm)
    optimizer_wdecay = {'weight_decay': prm.get('weight_decay', 0.0)}
    optimizer_no_decay = {'weight_decay': 0.0}
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    if 'optimizer_decay' in prm:
        net.classifier.apply(lambda m: m.reset_parameters())
        if prm['optimizer_decay']:
            net.classifier.apply(lambda m: setattr(m, 'weight', m.weight.to(device)))
            optimizer = torch.optim.SGD(
                [
                    {'params': net.conv1.parameters(), 'lr': lr, 'momentum': momentum},
                    {'params': net.layer1.parameters(), 'lr': lr, 'momentum': momentum},
                    {'params': net.layer2.parameters(), 'lr': lr, 'momentum': momentum},
                    {'params': net.classifier.parameters(), **optimizer_wdecay},
                ],
                **optimizer_no_decay
            )
        else:
            optimizer = torch.optim.SGD(
                [
                    {'params': net.conv1.parameters(), 'lr': lr, 'momentum': momentum},
                    {'params': net.layer1.parameters(), 'lr': lr, 'momentum': momentum},
                    {'params': net.layer2.parameters(), 'lr': lr, 'momentum': momentum},
                    {'params': net.classifier.parameters(), **optimizer_no_decay},
                ],
                **optimizer_wdecay
            )
    else:
        optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum)
    for epoch in range(1, 9):  # Note: epoch range is 1-8, not 0-7
        net.train