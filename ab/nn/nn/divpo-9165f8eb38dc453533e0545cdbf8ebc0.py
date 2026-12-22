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
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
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

def analyze_dataset(dataset):
    return len(dataset.classes), dataset.train_data[0][0].shape

def generate_dummy_data(batch_size, channels, height, width):
    return torch.randn(batch_size, channels, height, width)

def get_equivalent_channels(in_channels, layer_channels):
    return in_channels // layer_channels

def calculate_num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_optimal_channels(in_channels, max_params, layer_channels):
    channels = get_equivalent_channels(in_channels, layer_channels)
    model = Net(in_shape=(channels, 32, 32), out_shape=(10,), prm={}, device=torch.device('cpu'))
    num_params = calculate_num_params(model)
    while num_params <= max_params:
        channels *= 2
        model = Net(in_shape=(channels, 32, 32), out_shape=(10,), prm={}, device=torch.device('cpu'))
        num_params = calculate_num_params(model)
    return get_equivalent_channels(in_channels, channels // 2)

def _create_model(in_shape, out_shape, prm):
    in_channels = in_shape[1]
    max_params = 500000
    channels = get_optimal_channels(in_channels, max_params, layer_channels=32)
    model = Net(in_shape=(channels, 32, 32), out_shape=out_shape, prm=prm, device=torch.device('cpu'))
    return model

def _create_data_loaders(batch_size, shuffle):
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=shuffle)
    return train_loader, test_loader

def train_model(model, train_loader, test_loader, prm, device):
    model.train_setup(prm)
    for epoch in range(1, 16):
        model.learn(train_loader)
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        print(f'Epoch {epoch}, Accuracy: {accuracy}%')
    return model

def run_training(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = _create_model(in_shape, out_shape, prm)
    train_loader, test_loader = _create_data_loaders(batch_size=32, shuffle=True)
    model = train_model(model, train_loader, test_loader, prm, device)
    return model

def generate_model(in_shape, out_shape, prm):
    return run_training(in_shape, out_shape, prm)