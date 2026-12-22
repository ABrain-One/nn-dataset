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
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def calculate_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def prune_by_diff(models, target_params):
    best_diff = float('inf')
    best_model = None
    for model in models:
        diff = abs(target_params - calculate_params(model))
        if diff < best_diff:
            best_diff = diff
            best_model = model
    return best_model

def prune_by_size(models, max_size):
    best_size = float('inf')
    best_model = None
    for model in models:
        size = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if size < best_size:
            best_size = size
            best_model = model
    return best_model

def prune_by_diff_and_size(models, target_params, max_size):
    best_diff = float('inf')
    best_model = None
    for model in models:
        diff = abs(target_params - calculate_params(model))
        size = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if diff < best_diff or (diff == best_diff and size < best_size):
            best_diff = diff
            best_size = size
            best_model = model
    return best_model

def prune_by_flops(models, max_flops):
    best_flops = float('inf')
    best_model = None
    for model in models:
        flops = calculate_flops(model)
        if flops < best_flops:
            best_flops = flops
            best_model = model
    return best_model

def prune_by_diff_and_flops(models, target_params, max_flops):
    best_diff = float('inf')
    best_model = None
    for model in models:
        diff = abs(target_params - calculate_params(model))
        flops = calculate_flops(model)
        if diff < best_diff or (diff == best_diff and flops < best_flops):
            best_diff = diff
            best_flops = flops
            best_model = model
    return best_model

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pruned_models = []

    # Base model
    models = [Net(in_shape, out_shape, prm, device)]

    # Prune by diff
    best_model = prune_by_diff(models, target_params=500000)
    pruned_models.append(best_model)

    # Prune by size
    best_model = prune_by_size(models, max_size=500000)
    pruned_models.append(best_model)

    # Prune by diff and size
    best_model = prune_by_diff_and_size(models, target_params=500000, max_size=500000)
    pruned_models.append(best_model)

    # Prune by FLOPS
    best_model = prune_by_flops(models, max_flops=500000)
    pruned_models.append(best_model)

    # Prune by diff and FLOPS
    best_model = prune_by_diff_and_flops(models, target_params=500000, max_flops=500000)
    pruned_models.append(best_model)

    # Choose the model with the minimum difference from the target parameters
    final_model = min(pruned_models, key=lambda m: abs(500000 - calculate_params(m)))

    return final_model

def calculate_flops(model):
    flops = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            flops += m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
            flops += m.out_channels
        elif isinstance(m, nn.Linear):
            flops += m.in_features * m.out_features
            flops += m.out_features
    return flops

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_best_hyperparameters(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(in_shape, out_shape, prm)
    return model.optimizer.param_groups[0]

in_channels = 3
in_shape = (in_channels, 32, 32)  # channels-first (C, H, W)
out_shape = (10,)
prm = {'lr': 0.01, 'momentum': 0.9}
best_hyperparameters = get_best_hyperparameters(in_shape, out_shape, prm)
print(best_hyperparameters)