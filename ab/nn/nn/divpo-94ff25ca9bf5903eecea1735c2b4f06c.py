import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if hasattr(self, 'downsample'):
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

def check_shape(prm):
    return in_shape

def get_regularization_term(prm):
    if prm.get('weight_decay', 0.0) <= 0.0:
        return 0.0
    return nn.CrossEntropyLoss()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    model.criteria[0].to(device)
    return model, device

def learn(model, train_data, prm):
    model.learn(train_data)
    return model

def build_model(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model.to_cpu()
    model.criteria = nn.CrossEntropyLoss().to(model.device)
    return model

def validate_model(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def prune_model(model, prm, out_shape):
    total_params = count_params(model)
    target_params = int(prm.get('prune_ratio', 0.5) * total_params)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    pruning_ratio = prm.get('prune_ratio', 0.5)
    prune_ratio = pruning_ratio if pruning_ratio > 0 and pruning_ratio < 1 else 0.5
    target_params = int(prm.get('prune_ratio', 0.5) * total_params)

    def prune_block(m):
        if isinstance(m, nn.Conv2d):
            prune.l1_unstructured(m, name='weight', amount=prune_ratio)

    model.apply(prune_block)
    return model

def train_model(model, train_data, valid_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, device = train_setup(model, prm)
    prune_ratio = prm.get('prune_ratio', 0.5)
    if prune_ratio > 0 and prune_ratio < 1:
        model = prune_model(model, prm, valid_data.dataset.classes)
    valid_acc = validate_model(model, valid_data, device)
    for epoch in range(prm.get('epochs', 10)):
        model = learn(model, train_data, prm)
        train_acc = validate_model(model, train_data, device)
        print(f'Epoch {epoch + 1}/{prm.get("epochs", 10)}, Train Acc: {train_acc:.4f}, Valid Acc: {valid_acc:.4f}')
    return model

def generate_prm():
    prm = {'lr': 0.01, 'momentum': 0.9, 'epochs': 10, 'prune_ratio': 0.5}
    return prm

def target_shape(in_shape):
    return in_shape[1]

def get_input_specs():
    return (3, 32, 32), 'channels_first', 32