import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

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

    def get_complexity(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def get_workspace_size(model):
    return model.get_complexity() * 2.5 + 3e6

def validate_workspace_size(model, workspace_size):
    return get_workspace_size(model) <= workspace_size

def get_best_channels(model, workspace_size):
    best_channels = None
    best_complexity = float('inf')
    for in_channels in [32, 64, 96, 128, 160]:
        if in_channels * 6 * 6 * 64 <= best_complexity:
            for out_channels in [64, 128, 192, 256]:
                if (in_channels * 6 * 6 * out_channels) * 2.5 + 3e6 <= workspace_size:
                    model.features[1] = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
                    model.features[4] = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
                    complexity = model.get_complexity()
                    if complexity < best_complexity:
                        best_channels = (in_channels, out_channels)
                        best_complexity = complexity
    return best_channels

def make_best_channels(in_channels, num_classes, workspace_size):
    model = Net((in_channels, 32, 32), (num_classes,), {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.5}, torch.device('cpu'))
    if not validate_workspace_size(model, workspace_size):
        best_channels = get_best_channels(model, workspace_size)
        model = Net((in_channels, 32, 32), (num_classes,), {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.5}, torch.device('cpu'))
        model.features[1] = nn.Conv2d(best_channels[0], best_channels[1], kernel_size=3, stride=1, padding=1)
        model.features[4] = nn.Conv2d(best_channels[1], best_channels[1], kernel_size=3, stride=1, padding=1)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train_setup(prm)

def learn(model, train_data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def get_complexity(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate(model, val_data):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_data:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_and_evaluate(model, train_data, val_data, prm):
    train_setup(model, prm)
    for epoch in range(1, prm.get('epochs', 1) + 1):
        learn(model, train_data)
        acc = evaluate(model, val_data)
        print(f'Epoch {epoch}, Accuracy: {acc * 100:.2f}%')
    return model

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    workspace_size = 500000 if len(in_shape) == 4 else 200000
    channels = in_shape[1] if len(in_shape) == 4 else 3
    best_channels = (channels, 64)
    model = Net((channels, 32, 32), out_shape, prm, device)
    complexity = model.get_complexity()
    if complexity > workspace_size:
        model = make_best_channels(channels, out_shape[0], workspace_size)
    return model

def prm_to_best(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_channels = (32, 64)
    model = Net((32, 32, 32), out_shape, prm, device)
    complexity = model.get_complexity()
    if complexity > 500000:
        model = make_best_channels(32, out_shape[0], 500000)
    return model