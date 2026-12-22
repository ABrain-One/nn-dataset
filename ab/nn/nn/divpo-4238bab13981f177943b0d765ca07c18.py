import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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


def check_shape(prm):
    return [in_channels] + [64] * 3 + [out_classes]

def get_regular_shape(in_channels, out_classes):
    return [in_channels, 32, 32, 32, 64, 64, 64, out_classes]

def get_small_shape(in_channels, out_classes):
    return [in_channels, 32, 16, 16, 64, 32, out_classes]

def get_large_shape(in_channels, out_classes):
    return [in_channels, 32, 32, 32, 128, 64, out_classes]

def get_final_shape(in_channels, out_classes, prm):
    shape_fn = get_regular_shape
    if prm.get('small', False):
        shape_fn = get_small_shape
    elif prm.get('large', False):
        shape_fn = get_large_shape
    return shape_fn(in_channels, out_classes)

def prune_hyperparameters(prm):
    keys_to_remove = []
    for key in list(prm.keys()):
        if key.startswith('block_'):
            keys_to_remove.append(key)
    for key in keys_to_remove:
        del prm[key]
    return prm

def get_best_hyperparameters():
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'small': False,
        'large': False
    }
    return prune_hyperparameters(prm)

def get_random_hyperparameters(prm):
    keys = list(prm.keys())
    for _ in range(2):
        key = keys[torch.randint(len(keys), (1,)).item()]
        if key in ['small', 'large'] and torch.rand(1).item() < 0.5:
            prm[key] = not prm.get(key, False)
        else:
            prm[key] = torch.rand(1).item()
    return prune_hyperparameters(prm)

def get_best_channels(in_channels, out_classes, prm):
    best_channels = 32
    best_params = get_best_hyperparameters()
    for in_c in [16, 32, 64]:
        for out_c in [64, 128]:
            new_shape = get_final_shape(in_c, out_classes, best_params)
            net = Net(new_shape, (out_classes,), best_params, torch.device('cpu'))
            total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
            if total_params <= 500000 and in_c * out_c > best_channels:
                best_channels = in_c * out_c
    return best_channels

def get_random_channels(in_channels, out_classes, prm):
    for _ in range(100):
        new_channels = torch.randint(16, 64, (1,)).item()
        new_shape = get_random_shape(in_channels, out_classes, prm)
        net = Net(new_shape, (out_classes,), prm, torch.device('cpu'))
        total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        if total_params <= 500000:
            return new_channels
    return get_best_channels(in_channels, out_classes, prm)

def get_random_shape(in_channels, out_classes, prm):
    prm = get_random_hyperparameters(prm)
    new_channels = get_random_channels(in_channels, out_classes, prm)
    return get_final_shape(new_channels, out_classes, prm)

def get_edge_hyperparameters(prm):
    keys_to_remove = ['large', 'small']
    for key in list(prm.keys()):
        if key.startswith('block_') and key not in keys_to_remove:
            keys_to_remove.append(key)
    for key in keys_to_remove:
        if key in prm:
            del prm[key]
    return prm

def make_model_edge_friendly(prm):
    prm = get_edge_hyperparameters(prm)
    in_channels = 3
    out_classes = 10
    in_shape = [in_channels, 32, 32]
    new_shape = get_final_shape(in_channels, out_classes, prm)
    net = Net(new_shape, (out_classes,), prm, torch.device('cpu'))
    total_params