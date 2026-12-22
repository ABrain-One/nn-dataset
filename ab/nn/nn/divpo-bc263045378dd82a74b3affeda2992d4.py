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
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def get_volume(model):
    return sum(p.numel() for p in model.parameters())

def prune_by_percentile(model, percentile):
    total_params = get_volume(model)
    threshold = total_params * (100 - percentile) / 100
    for param in model.parameters():
        if param.sum() < threshold:
            param.data.zero_()

def prune_by_max(model, max_percent):
    total_params = get_volume(model)
    max_to_zero = total_params * max_percent / 100
    for param in model.parameters():
        if param.abs().sum() > max_to_zero:
            param.data = param.data * (1 - max_percent / 100)

def prune_by_threshold(model, threshold):
    for param in model.parameters():
        if param.abs().sum() > threshold:
            param.data = param.data * (1 - threshold)

def prune_by_threshold_magnitude(model, threshold_magnitude):
    for param in model.parameters():
        if torch.abs(param).max().item() > threshold_magnitude:
            param.data = param.data * (1 - threshold_magnitude)

def prune_by_threshold_max(model, threshold_max):
    for param in model.parameters():
        if param.abs().max().item() > threshold_max:
            param.data = param.data * (1 - threshold_max)

def prune_by_threshold_min(model, threshold_min):
    for param in model.parameters():
        if param.abs().min().item() < threshold_min:
            param.data = param.data * (1 - threshold_min)

def prune_by_threshold_min_max(model, threshold_min, threshold_max):
    for param in model.parameters():
        if param.abs().min().item() < threshold_min and param.abs().max().item() > threshold_max:
            param.data = param.data * (1 - threshold_min)

def prune_by_threshold_max_min(model, threshold_max, threshold_min):
    for param in model.parameters():
        if param.abs().max().item() > threshold_max and param.abs().min().item() < threshold_min:
            param.data = param.data * (1 - threshold_max)

def prune_by_threshold_min_max_max(model, threshold_min, threshold_max_1, threshold_max_2):
    for param in model.parameters():
        if param.abs().min().item() < threshold_min and param.abs().max().item() > threshold_max_1 and param.abs().max().item() > threshold_max_2:
            param.data = param.data * (1 - threshold_min)

def prune_by_threshold_min_max_min(model, threshold_min_1, threshold_min_2, threshold_max):
    for param in model.parameters():
        if param.abs().min().item() > threshold_min_1 and param.abs().max().item() > threshold_min_2 and param.abs().min().item() < threshold_max:
            param.data = param.data * (1 - threshold_max)

def prune_by_threshold_min_min_max(model, threshold_min_1, threshold_min_2, threshold_max):
    for param in model.parameters():
        if param.abs().min().item() > threshold_min_1 and param.abs().min().item() < threshold_min_2 and param.abs().max().item() > threshold_max:
            param.data = param.data * (1 - threshold_max)

def prune_by_threshold_min_min_min(model, threshold_min_1, threshold_min_2, threshold_min_3):
    for param in model.parameters():
        if param.abs().min().item() > threshold_min_1 and param.abs().min().item() < threshold_min_2 and param.abs().min().item() < threshold_min_3:
            param.data = param.data * (1 - threshold_min_3)

def prune_by_threshold_min_min_min_max(model, threshold_min_1, threshold_min_2, threshold_min_3, threshold_max):
    for param in model.parameters():
        if param.abs().min().item() > threshold_min_1 and param.abs().min().item() < threshold_min_2 and param.abs().min().item() < threshold_min_3 and param.abs().max().item() > threshold_max:
            param.data = param.data * (1 - threshold_max)

def prune_by_threshold_min_min_max_min(model, threshold_min_1, threshold_min_2, threshold_max_1, threshold_min_3):
    for param in model.parameters():
        if param.abs().min().item() > threshold_min_1 and param.abs().min().item() < threshold_min_2 and param.abs().max().item() > threshold_max_1 and param.abs().min().item() < threshold_min_3:
            param.data = param.data * (1 - threshold_min_3)

### Response: