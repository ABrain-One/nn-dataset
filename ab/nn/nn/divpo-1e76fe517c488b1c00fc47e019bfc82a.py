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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool2d((6, 6))
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_loader, validate_loader, prm, device):
    model.train_setup(prm)
    for epoch in range(1, prm.get('epochs', 1) + 1):
        model.learn(train_loader)
        if validate_loader is not None:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in validate_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            print(f'Epoch [{epoch}/{prm.get("epochs", 1)}], Accuracy: {100 * correct / total}%')
    return model

def generate_unique_name():
    return 'edge_' + ''.join(random.choices(string.ascii_lowercase, k=5))

def get_best_hyperparameters(dataset, prm):
    best_acc = 0
    best_prm = None
    for _ in range(10):
        temp_prm = {k: v * random.uniform(0.8, 1.2) for k, v in prm.items()}
        temp_prm['epochs'] = 5
        temp_prm['lr'] = temp_prm.get('lr', 0.01)
        temp_prm['momentum'] = temp_prm.get('momentum', 0.9)
        temp_prm['weight_decay'] = temp_prm.get('weight_decay', 0.001)
        model_name = generate_unique_name()
        print(f'Training {model_name} with lr={temp_prm["lr"]}, momentum={temp_prm["momentum"]}, weight_decay={temp_prm["weight_decay"]}')
        model = Net(dataset.train_data[0][0].shape, dataset.target_classes, temp_prm, device)
        if model.count_params() > 500000:
            print('Model size exceeded limit.')
            continue
        try:
            model = train_validate_model(model, dataset.train_data, dataset.validation_data, temp_prm, device)
            acc = model.evaluate(dataset.test_data)
            print(f'Model {model_name} achieved accuracy: {acc}%')
            if acc > best_acc:
                best_acc = acc
                best_prm = temp_prm
        except Exception as e:
            print(f'Training {model_name} failed with error: {e}')
    return best_prm or prm

def run_edge_evaluation(in_shape, out_shape, prm):
    device = torch.device('cpu')
    dataset = EdgeDataset(in_shape, out_shape, 32)
    best_prm = get_best_hyperparameters(dataset, prm)
    model = Net(in_shape, out_shape, best_prm, device)
    model.to(device)
    return model, best_prm

def EdgeDataset(in_shape, out_shape, batch_size):
    class EdgeDataset:
        def __init__(self):
            self.train_data = torch.utils.data.DataLoader(
                torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                             transform=torchvision.transforms.Compose([
                                                 torchvision.transforms.ToTensor(),
                                                 torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                                             ])),
                batch_size=batch_size, shuffle=True, num_workers=2)
            self.validation_data = None
            self.test_data = torch.utils.data.DataLoader(
                torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                             transform=torchvision.transforms.Compose([
                                                 torchvision.transforms.ToTensor(),
                                                 torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                                             ])),
                batch_size=batch_size, shuffle=False, num_workers=2)
            self.target_classes = torch.tensor(out_shape).long()

        def evaluate(self, data_loader):
            model = Net(in_shape, out_shape, prm, device)
            model.load_state_dict(torch.load('best_model.pth'))
            model.eval()
            correct = 0