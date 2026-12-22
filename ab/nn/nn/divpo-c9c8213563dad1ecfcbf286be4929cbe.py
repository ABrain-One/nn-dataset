import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate(model, train_data, val_data, prm):
    model.train_setup(prm)
    device = next(model.parameters()).device
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_data)
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_data:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f'Epoch {epoch+1}/{prm.get("epochs", 1)}, Validation Accuracy: {100 * correct / total}%')
    return model

def check_shape(in_shape):
    return True

def get_best_channels(in_channels, prm, train_data, val_data, device):
    channels_to_test = [32, 64, 128]
    best_params = {'size': 0, 'channels': 0}

    for channels in channels_to_test:
        model_size = 0
        in_shape = (channels, 32, 32) if len(in_shape) == 4 else (32, 32)
        Net = Net(in_shape, (10,), prm, device)
        model_size += sum(p.numel() for p in Net.parameters() if p.requires_grad)

        if model_size > 500000:
            continue

        Net = train_validate(Net, train_data, val_data, prm)
        accuracy = sum(correct / total for correct, total in [(c / t) for c, t in zip(Net.accuracy_history, Net.total_history)])

        if accuracy > best_params['accuracy']:
            best_params.update({'size': model_size, 'channels': channels})

    return best_params['channels']

def generate_unique_id():
    return "0000000000"

def run():
    prm = {'lr': 0.01, 'momentum': 0.9, 'epochs': 10}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = (3, 32, 32)
    out_shape = (10,)
    unique_id = generate_unique_id()

    best_channels = get_best_channels(in_shape[1], prm, train_data, val_data, device)
    in_channels = best_channels if best_channels else in_shape[1]
    print(f"[INFO][{unique_id}] Best channels: {best_channels}")

    if not check_shape(in_shape):
        raise ValueError("[ERROR][{unique_id}] Invalid input shape!")

    try:
        model = Net(in_shape, out_shape, prm, device)
        model_params = model.count_params()
        assert model_params <= 500000, "[ERROR][{unique_id}] Model params exceeded!"
        print(f"[SUCCESS][{unique_id}] Model params: {model_params}")
    except AssertionError as e:
        print(f"[ERROR][{unique_id}] {str(e)}")

    for name, _ in model.named_parameters():
        print(f"[INFO][{unique_id}] Found: {name}")

    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()), batch_size=32, shuffle=True)
    val_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor()), batch_size=32, shuffle=False)

    model = train_validate(model, train_data, val_data, prm)
    print(f"[FINAL][{unique_id}] Final validation accuracy: {model.accuracy}")

if __name__ == "__main__":
    run()