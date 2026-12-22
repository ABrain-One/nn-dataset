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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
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
        x = self.pool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_loader, validate_loader, device, prm):
    model.train_setup(prm)
    for epoch in range(1):  # only one epoch to estimate parameters
        model.learn(train_loader)
        with torch.no_grad():
            correct = 0
            total = 0
            for images, labels in validate_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            print(f'Epoch [{epoch + 1}], Accuracy: {100 * correct / total}%')
    return model.count_params()

def generate_unique_model_name():
    return 'TinyC10_' + ''.join(random.choices(string.ascii_uppercase + string.digits, k=5))

def run(in_shape, out_shape, prm, initial_budget):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    name = generate_unique_model_name()
    print(f'Starting run {name} on {device.type.upper()} with budget {initial_budget}')

    # Generate a random configuration within the allowed parameter budget
    params = 0
    while params <= initial_budget:
        prm = {
            'lr': random.uniform(0.001, 0.01),
            'momentum': random.uniform(0.8, 0.99),
            'dropout': random.uniform(0.1, 0.4) if params < initial_budget * 0.7 else 0.0,
            'weight_decay': 5e-4 if params < initial_budget * 0.5 else 0.0,
        }

        model = Net(in_shape, out_shape, prm, device)
        params = model.count_params()

    # Generate a random dataset shape (channels, height, width)
    channels = 3
    height = 32
    width = 32
    dataset_shape = (channels, height, width) if random.random() < 0.5 else (height, width, channels)

    # Generate dummy train/validation datasets
    train_dataset = torch.utils.data.TensorDataset(torch.randn(10000, *dataset_shape), torch.randint(0, 10, (10000,)))
    validate_dataset = torch.utils.data.TensorDataset(torch.randn(2000, *dataset_shape), torch.randint(0, 10, (2000,)))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    validate_loader = torch.utils.data.DataLoader(validate_dataset, batch_size=32)

    # Train the model and estimate its parameters
    params_trained = train_validate_model(model, train_loader, validate_loader, device, prm)

    # Output the final model definition
    print(f'Final model structure (params <= {initial_budget}):')
    print(model)
    print(f'Total parameters: {params_trained}')
    return params_trained