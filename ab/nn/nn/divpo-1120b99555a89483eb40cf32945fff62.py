import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def configure_optimizers(model, prm):
    return torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
        weight_decay=0.0001
    )

def accuracy(outputs, labels):
    _, predicted = torch.max(outputs, 1)
    return (predicted == labels).sum().item() / labels.size(0)

def train_epoch(model, data_loader, prm):
    model.train()
    for inputs, labels in data_loader:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def validate_epoch(model, data_loader):
    model.eval()
    total_loss, total_accuracy, total_samples = 0.0, 0.0, 0.0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            outputs = model(inputs)
            loss = model.criteria(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            total_accuracy += accuracy(outputs, labels) * labels.size(0)
            total_samples += labels.size(0)
    avg_loss = total_loss / total_samples
    avg_accuracy = total_accuracy / total_samples
    return avg_loss, avg_accuracy

def train(model, train_data_loader, val_data_loader, prm, num_epochs):
    model.train_setup(prm)
    for epoch in range(num_epochs):
        train_epoch(model, train_data_loader, prm)
        avg_loss, avg_accuracy = validate_epoch(model, val_data_loader)
        print(f'Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.4f} - Accuracy: {avg_accuracy:.4f}')
    return model

def get_model():
    prm = {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.2}
    in_shape = (3, 32, 32)  # (channels, height, width) for CIFAR-10
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model.to(torch.device('cpu'))
    return model

def get_input_specs():
    return [('x', (3, 32, 32))]

def get_expected_latency():
    return 0.25

def get_memory_usage():
    return 500000

def get_pruned_model(model, sparsity):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_to_prune = int(total_params * sparsity)
    pruned_params = []

    for name, param in model.named_parameters():
        if param.requires_grad and len(pruned_params) < params_to_prune:
            pruned_params.append(param)

    for param in pruned_params:
        param.requires_grad = False

    return model