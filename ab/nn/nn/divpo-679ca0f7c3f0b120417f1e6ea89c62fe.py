import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_valid_size(prm):
    return prm.get('batch_size', 128)  # Batch size for training/validation

def learn_rate(prm):
    return prm.get('lr', 0.01)  # Default learning rate

def momentum(prm):
    return prm.get('momentum', 0.9)  # Default momentum

def get_transforms(train):
    transforms = []
    transforms.append(torchvision.transforms.ToTensor())
    if train:
        transforms.append(torchvision.transforms.RandomCrop((32, 32), padding=4))
        transforms.append(torchvision.transforms.RandomHorizontalFlip())
    return torchvision.transforms.Compose(transforms)

def train_setup(net, prm, device):
    net.train_setup(prm)
    net.to(device)

def get_dataset(is_train, in_shape, prm, download=True):
    assert not (is_train and prm.get('val_subset', 0) != 0)  # no subset for training
    transforms = get_transforms(is_train)
    dataset = torchvision.datasets.CIFAR10(root='./data', train=is_train, download=download, transform=transforms)
    subset_size = int(len(dataset) * (1 - prm.get('val_subset', 0))) if is_train else len(dataset)
    return torch.utils.data.DataLoader(dataset, batch_size=train_valid_size(prm), num_workers=4, shuffle=is_train)

def learn_data(net, prm, device):
    train_data = get_dataset(True, net.stem[0].in_channels, prm)
    net.learn(train_data)

def final_validate(net, prm, device):
    net.eval()
    with torch.no_grad():
        val_data = get_dataset(False, next(iter(net.parameters())).shape[1:], prm, download=False)
        criterion = nn.CrossEntropyLoss().to(device)
        total_loss = total_correct = 0
        for inputs, labels in val_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == labels).sum().item()
        avg_loss = total_loss / len(val_data.dataset)
        accuracy = total_correct / len(val_data.dataset)
        print(f'Validation loss: {avg_loss:.4f}, Validation accuracy: {accuracy:.4f}')
        return avg_loss, accuracy

def plan_hyperparameters(prm):
    lr = learn_rate(prm)
    momentum_value = momentum(prm)
    return {'lr': lr, 'momentum': momentum_value}

def design_model(in_shape, out_shape, prm):
    prm = plan_hyperparameters(prm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Net(in_shape, out_shape, prm, device)
    assert net.count_params() <= 500000
    return net