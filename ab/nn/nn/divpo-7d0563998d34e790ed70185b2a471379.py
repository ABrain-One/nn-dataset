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
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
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
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def get_learning_rate(model):
    return next(iter(model.optimizer.param_groups))['lr']

def learn(data_loader, model):
    model.learn(data_loader)

def create_model(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model.to(torch.device('cpu'))  # Ensure the model is on CPU
    model.apply(lambda m: next(p for p in m.parameters() if p.requires_grad))  # Ensure no params are skipped
    return model.to(torch.device('cpu'))  # Return the model with its parameters on CPU

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def evaluate_model(model, val_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def get_next_hyperparameters(trial):
    if trial.suggest_categorical('optimizer', ['Adam', 'SGD']) == 'Adam':
        return {'lr': trial.suggest_loguniform('lr', 1e-5, 1e-2)}
    else:  # SGD
        return {
            'lr': trial.suggest_loguniform('lr', 1e-5, 1e-2),
            'momentum': trial.suggest_uniform('momentum', 0.8, 0.999),
        }

def train_model(model, train_loader, val_loader, prm):
    for epoch in range(prm.get('epochs', 10)):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            model.optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            model.optimizer.step()

        # Evaluate the model using the validation dataset
        accuracy = evaluate_model(model, val_loader)
        print(f'Epoch {epoch + 1}/{prm.get("epochs", 10)}, Validation Accuracy: {accuracy:.4f}')
        if accuracy >= 0.85:  # Early stopping condition
            print('Validation accuracy reached 85%, stopping training.')
            break