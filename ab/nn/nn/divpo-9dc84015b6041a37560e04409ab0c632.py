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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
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

def train_validate_model(model, train_data, val_data, prm, device):
    model.train_setup(prm)
    epochs = 1
    for epoch in range(epochs):
        model.learn(train_data)
        val_loss, val_accuracy = validate_model(model, val_data, prm, device)
        print(f'Epoch {epoch+1}/{epochs} - Validation Loss: {val_loss:.4f} Validation Accuracy: {val_accuracy:.4f}')

def validate_model(model, val_data, prm, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            loss = nn.CrossEntropyLoss()(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
    val_loss /= total
    val_accuracy = correct / total
    return val_loss, val_accuracy

def get_best_hyperparams(model, train_data, val_data, prm, device):
    best_loss = float('inf')
    best_params = None
    for lr in [0.001, 0.01, 0.05]:
        for momentum in [0.8, 0.9, 0.99]:
            prm['lr'], prm['momentum'] = lr, momentum
            model.train_setup(prm)
            train_validate_model(model, train_data, val_data, prm, device)
            val_loss = validate_model(model, val_data, prm, device)[0]
            if val_loss < best_loss:
                best_loss = val_loss
                best_params = prm.copy()
    return best_params

def generate_unique_id():
    import uuid
    return str(uuid.uuid4())

def run():
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'dropout': 0.2,
        'model_id': generate_unique_id()
    }
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = (3, 32, 32)  # (C, H, W)
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device)
    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()), batch_size=32, shuffle=True)
    val_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor()), batch_size=32, shuffle=False)
    best_params = get_best_hyperparams(model, train_data, val_data, prm, device)
    model_id = best_params.get('model_id', generate_unique_id())
    model.to(device)
    train_validate_model(model, train_data, val_data, best_params, device)
    print(f'Best Model ID: {model_id}')
    print(f'Total Parameters: {model.count_params()}')
    return model_id, model.count_params()

# Entry point to the script
if __name__ == "__main__":
    run()