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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def check_accuracy(loader, model, device="cuda"):
    model.eval()
    num_correct = 0
    num_samples = 0
    model.to(device)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)
    model.train()
    return num_correct.float() / num_samples

def train_model(model, train_loader, val_loader, prm, device):
    model.train_setup(prm)
    best_acc = 0.0
    for epoch in range(10):  # 10 epochs for this edge-friendly budget
        model.learn(train_loader)
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                scores = model(x)
                _, predictions = scores.max(1)
                acc = (predictions == y).sum().float() / y.size(0)
                print(f'Epoch {epoch} Validation Accuracy: {acc.item()}')
                if acc > best_acc:
                    best_acc = acc
    print(f'Best Validation Accuracy: {best_acc.item()}')
    return model

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def train(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    assert get_model_size(model) <= 500000, "Model size exceeds the limit."

    # Dummy data to represent train_loader and val_loader
    train_data = [torch.randn(32, 3, 32, 32), torch.randint(0, 10, (32,))]
    val_data = [torch.randn(32, 3, 32, 32), torch.randint(0, 10, (32,))]
    train_loader = torch.utils.data.DataLoader(list(zip(*train_data)), batch_size=32, shuffle=True)
    val_loader = torch.utils.data.DataLoader(list(zip(*val_data)), batch_size=32, shuffle=False)

    # Train model with the provided hyperparameters
    model = train_model(model, train_loader, val_loader, prm, device)
    return model

# Generate a unique name based on the hyperparameters
def get_model_name(prm):
    keys = list(prm.keys())
    keys.sort()
    name_parts = []
    for key in keys:
        name_parts.append(f"{key}_{prm[key]}")
    return f"edge_cifar10_{'_'.join(name_parts)}"

# Entry point for model generation
def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = get_model_name(prm)
    print(f"Generating model: {model_name}")
    model = train(in_shape, out_shape, prm)
    return model

# Example of generating a model with a given set of hyperparameters
# prm = {'lr': 0.01, 'momentum': 0.9}
# model = generate_model(in_shape, out_shape, prm)