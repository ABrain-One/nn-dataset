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
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, prm, device):
    model.train_setup(prm)
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_data)
        val_loss, val_accuracy = validate_model(model, train_data, device)
        print(f'Epoch {epoch + 1}/{prm.get("epochs", 1)} - Val Loss: {val_loss:.4f} - Val Accuracy: {val_accuracy:.4f}')
    return model

def validate_model(model, val_data, device):
    model.to(device)
    model.eval()
    total_loss, total_correct = 0, 0
    with torch.no_grad():
        for inputs, labels in val_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            total_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_correct += (predicted == labels).sum().item()
    avg_loss = total_loss / len(val_data.dataset)
    avg_accuracy = total_correct / len(val_data.dataset)
    return avg_loss, avg_accuracy

def plan_hyperparameters(trial):
    prm = {
        'lr': trial.suggest_float('lr', 1e-4, 1e-1, log=True),
        'momentum': trial.suggest_float('momentum', 0.5, 0.99),
        'epochs': 10,
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    }
    return prm

def run_training(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor())
    val_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor())
    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_data = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
    prm = plan_hyperparameters(optuna.trial.Trial())
    model = train_validate_model(model, train_data, prm, device)
    return model.count_params()

def export_model(out_dir):
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}
    params_limit = 500000
    edge_friendly_latency_limit = True

    actual_params = run_training(in_shape, out_shape, prm)
    assert actual_params <= params_limit, "Model exceeds the parameter limit."

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor())
    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    model = train_validate_model(model, train_data, prm, device)

    dummy_input = torch.randn(1, *in_shape)
    optimized_trace_model = torch.jit.trace(model, dummy_input)
    optimized_script_model = torch.jit.script(optimized_trace_model)

    export_path = out_dir + '/model.pth'
    torch.jit.save(optimized_script_model, export_path)
    print(f"Model exported to {export_path}")