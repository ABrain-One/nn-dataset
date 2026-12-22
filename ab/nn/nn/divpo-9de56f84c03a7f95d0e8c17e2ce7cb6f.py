import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # this is 3 for CIFAR-10
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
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
        x = self.stem(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def calculate_flops(input_shape):
    dummy_input = torch.randn(input_shape, device='cpu')
    net = Net(in_shape=input_shape, out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device='cpu')
    flops = torchvision.utils.flops_counter.get_model_complexity_info(net, input_size=input_shape[1:], print_per_layer_stat=False)[0]
    return flops

def prune_hyperparameters(input_shape, target_params):
    best_flops = float('inf')
    best_prm = None
    for lr in [0.01, 0.001]:
        for momentum in [0.9, 0.8]:
            prm = {'lr': lr, 'momentum': momentum}
            flops = calculate_flops(input_shape)
            if flops <= target_params and flops < best_flops:
                best_flops = flops
                best_prm = prm
    return best_prm or {'lr': 0.01, 'momentum': 0.9}

def fetch_pretrained():
    return None

def generate_random_hyperparameters():
    lr_candidates = [1e-3, 1e-2, 1e-1, 1e0]
    momentum_candidates = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    return {'lr': np.random.choice(lr_candidates), 'momentum': np.random.choice(momentum_candidates)}

def train_setup(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model, prm

def get_optimizer(model, prm):
    return torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])

def train_epoch(train_data, model, criterion, optimizer, device):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    return model

def validate_model(val_data, model, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_model(train_data, val_data, model, prm, device, epochs=10):
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, prm)
    for epoch in range(epochs):
        model = train_epoch(train_data, model, criterion, optimizer, device)
        val_acc = validate_model(val_data, model, device)
        print(f'Epoch {epoch+1}/{epochs}, Val Acc: {val_acc:.4f}')
    return model

def run():
    in_shape = (3, 32, 32)  # (C, H, W) for CIFAR-10
    out_shape = (10, 1)
    prm = generate_random_hyperparameters()
    device = torch.device('cpu')
    
    model = Net(in_shape, out_shape, prm, device)
    pruned_prm = prune_hyperparameters(in_shape, 500000)
    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()), batch_size=32, shuffle=True)
    val_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor()), batch_size=32, shuffle=True)
    
    trained_model = train_model(train_data, val_data, model, pruned_prm, device, epochs=10)
    return trained_model

# Entry point for the script to generate a new model
if __name__ == '__main__':
    run()