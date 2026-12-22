import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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
            momentum=prm.get('momentum', 0.9),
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

    def get_penalty(self, prm):
        # Optional: implement weight decay for better convergence
        return sum(p.abs().sum() * prm.get('weight_decay', 0.001) for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, validate_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    weight_decay = prm.get('weight_decay', 0.0) if 'weight_decay' in prm else 0.0
    if 'weight_decay' in prm:
        prm['weight_decay'] += model.get_penalty(prm) / len(train_data)
    model.to(device)
    for epoch in range(prm['epochs']):
        model.learn(train_data)
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in validate_data:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f'Epoch {epoch+1}/{prm["epochs"]} - Accuracy: {100 * correct / total:.2f}%')
    return model

def create_model(in_shape, out_shape, prm):
    # Derive the expected input channels from the input shape
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    # Summarize the model to check the total parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total Parameters: {total_params}')
    return model

def get_best_hyperparameters(in_shape, out_shape, prm):
    # This function should find the best learning rate and momentum
    # For the sake of the example, it returns a fixed combination
    return {'lr': 0.01, 'momentum': 0.9}

def generate_prm(in_shape, out_shape, prm):
    # Generate a new hyperparameter dictionary with the best values
    best_prm = get_best_hyperparameters(in_shape, out_shape, prm)
    best_prm.update({'epochs': 10, 'dropout': 0.2})
    return best_prm

def train_model(in_shape, out_shape, prm):
    # Ensure prm has the expected keys
    assert 'epochs' in prm, 'Missing required key "epochs" in prm'
    assert 'dropout' in prm, 'Missing required key "dropout" in prm'

    # Generate the final hyperparameter dictionary
    final_prm = generate_prm(in_shape, out_shape, prm)

    # Create the model with the final hyperparameters
    model = create_model(in_shape, out_shape, final_prm)

    # Prepare the dataset (CIFAR-10 with normalization)
    normalize = nn.ModuleList([
        nn.Sequential(nn.AdaptiveAvgPool2d((6, 6)), nn.Flatten()),
        nn.Sequential(nn.AdaptiveAvgPool2d((6, 6)), nn.Flatten()),
    ])
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                                 transform=torchvision.transforms.Compose([
                                                     torchvision.transforms.ToTensor(),
                                                     torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                                                      (0.2023, 0.1994, 0.2010)),
                                                     normalize[0]
                                                 ]))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)

    validate_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                                    transform=torchvision.transforms.Compose([
                                                        torchvision.transforms.ToTensor(),
                                                        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                                                         (0.2023, 0.1994, 0.2010)),
                                                        normalize[1]
                                                    ]))
    validate_loader = torch.utils.data.DataLoader(validate_dataset, batch_size=32)

    # Train the model
    trained_model = train_validate_model(model, train_loader, validate_loader, final_prm)
    return trained_model