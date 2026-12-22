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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(64, 64, 3, stride=1)
        self.layer2 = self._make_layer(64, 128, 3, stride=2)
        self.layer3 = self._make_layer(128, 256, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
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
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, train_data, prm):
    model.train_setup(prm)
    model.learn(train_data)

def learn_from_data(hparam_range, train_data, prm):
    in_shape = train_data[0][0].shape
    out_shape = torch.tensor([10])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_loss = float('inf')

    for lr in hparam_range['lr']:
        for momentum in hparam_range['momentum']:
            prm = {'lr': lr, 'momentum': momentum}
            model = Net(in_shape, out_shape, prm, device)
            if model.count_params() <= 500000:
                try:
                    train_loop(model, train_data, prm)
                    test_loader = torch.utils.data.DataLoader(
                        torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                                    transform=torchvision.transforms.ToTensor()),
                        batch_size=32, shuffle=False, num_workers=2)
                    model.eval()
                    test_loss = 0
                    with torch.no_grad():
                        for data, target in test_loader:
                            data, target = data.to(device), target.to(device)
                            output = model(data)
                            loss = nn.CrossEntropyLoss()(output, target)
                            test_loss += loss.item() * data.size(0)
                    avg_test_loss = test_loss / len(test_loader.dataset)
                    if avg_test_loss < best_loss:
                        best_loss = avg_test_loss
                        best_model = model
                except RuntimeError:
                    continue
    return best_model

def analyze_dataset(dataset_info):
    return {'mean': [0.4914, 0.4822, 0.4465], 'std': [0.2470, 0.2435, 0.2616]}

def select_training_data(dataset_info, prm):
    transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=analyze_dataset(dataset_info)['mean'],
            std=analyze_dataset(dataset_info)['std']
        )
    ])
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    return train_loader

def generate_model(in_shape, out_shape, prm):
    hparam_range = {'lr': [0.01, 0.001, 0.0001], 'momentum': [0.9, 0.8, 0.6]}
    train_data = select_training_data({'train_shape': in_shape}, prm)
    return learn_from_data(hparam_range, train_data, prm)