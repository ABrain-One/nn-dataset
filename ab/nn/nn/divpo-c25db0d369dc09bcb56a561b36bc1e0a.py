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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_loader, valid_loader, prm):
    model.train_setup(prm)
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_loader)
        with torch.no_grad():
            correct = 0
            total = 0
            for images, labels in valid_loader:
                images = images.to(model.device)
                labels = labels.to(model.device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            print(f'Epoch {epoch+1}/{prm.get("epochs", 1)}, Validation Accuracy: {(correct / total) * 100:.2f}%')

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['epochs'] = 10  # for faster convergence in this budget
    train_data = [torch.rand(32, *in_shape[1:]), torch.randint(0, 10, (32,))]
    valid_data = [torch.rand(64, *in_shape[1:]), torch.randint(0, 10, (64,))]
    train_validate_model(model, iter(train_data), iter(valid_data), prm)
    return model.to(device).eval()

def get_model_complexity_params(model):
    return {'params': model.count_params()}

def get_best_hyperparams(trial):
    return {'lr': trial.suggest_float('lr', 1e-4, 1e-1, log=True), 'momentum': trial.suggest_float('momentum', 0.8, 0.999)}

def train_v1(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v2(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    if 'epochs' in prm:
        prm['epochs'] = 15
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v3(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v4(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v5(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v6(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v7(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    if 'epochs' in prm:
        prm['epochs'] = 20
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v8(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v9(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    best_params = get_best_hyperparams(None)
    best_params.update(get_model_complexity_params(model))
    return best_params, model

def train_v10(in_shape, out_shape, prm):
    model = generate_model(in_shape, out_shape, prm)
    if 'epochs' in prm:
        prm['epochs']