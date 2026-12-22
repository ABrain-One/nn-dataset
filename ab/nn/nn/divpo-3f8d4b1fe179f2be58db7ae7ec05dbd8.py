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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_shape(in_shape):
    # Use in_channels from in_shape for compatibility
    return [(in_shape[1], 32, 32), (32,)]

def get_best_channels(in_shape, prm, train_data, device):
    # Optimize channels here; return best (conv_channels, test_error)
    best_error = float('inf')
    best_channels = 32
    for channels in [32, 64, 128]:
        model_shape = get_model_shape((in_shape[0], channels, 32, 32))
        model = Net(in_shape, out_shape=tuple(), prm=prm, device=device)
        params = count_params(model)
        if params > 500000:
            continue
        try:
            model.learn(train_data)
            error = validate(model, device, train_data)
            if error < best_error:
                best_error, best_channels = error, channels
        except RuntimeError:
            continue
    return best_channels, best_error

def validate(model, device, data_loader):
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
    return 1 - correct / total

def run_training(in_shape, out_shape, prm, device, train_data):
    conv_channels, _ = get_best_channels(in_shape, prm, train_data, device)
    model_shape = get_model_shape((in_shape[0], conv_channels, 32, 32))
    model = Net(in_shape, out_shape, prm, device)
    return model, count_params(model)