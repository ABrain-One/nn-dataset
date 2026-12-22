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
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, valid_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    best_valid_acc = 0.0

    for epoch in range(int(prm.get('epochs', 10))):
        model.learn(train_data)

        model.eval()
        valid_loss = 0.0
        valid_corrects = 0

        with torch.no_grad():
            for inputs, labels in valid_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = nn.CrossEntropyLoss()(outputs, labels)
                valid_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                valid_corrects += torch.sum(preds == labels.data)

        epoch_loss = valid_loss / len(valid_data.dataset)
        epoch_acc = valid_corrects.double() / len(valid_data.dataset)

        print(f'Epoch {epoch+1}/{int(prm.get("epochs", 10))} - Valid Loss: {epoch_loss:.4f} - Valid Acc: {epoch_acc:.4f}')

        if epoch_acc > best_valid_acc:
            best_valid_acc = epoch_acc
            torch.save(model.state_dict(), 'best_model.pth')

    return model

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def create_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'epochs': 10,
        'weight_decay': 0.0005
    }
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def analyze_model(model, in_shape, out_shape, prm):
    total_params = get_model_size(model)
    print(f'Total Model Params: {total_params}')
    edge_friendly_size = total_params <= 500000
    print(f'Edge-friendly Model Size: {edge_friendly_size}')

    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()), batch_size=32, shuffle=True)
    valid_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor()), batch_size=32, shuffle=False)

    model_size_before = get_model_size(model)
    model = train_validate_model(model, train_data, valid_data, prm)
    model_size_after = get_model_size(model)
    latency_improvement = (model_size_before - model_size_after) / model_size_before
    print(f'Model Size After Training: {model_size_after}')
    print(f'Latency Improvement: {latency_improvement}')

    model_edges = create_model(in_shape, out_shape, prm)
    model_full = Net(in_shape, out_shape, prm, device)
    model_edges_size = get_model_size(model_edges)
    model_full_size = get_model_size(model_full)
    print(f'Model Edges Size: {model_edges_size}')
    print(f'Model Full Size: {model_full_size}')

    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_train_parameters(prm):
    return {
        'lr': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9)
    }

def get_model_configuration():
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = get_train_parameters({})
    return in_shape, out_shape, prm

def define_model():
    in_shape, out_shape, prm = get_model_configuration()
    model = create_model(in_shape, out_shape, prm)
    return model

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return