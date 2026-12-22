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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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

    def get_architecture(self):
        layers = []
        for layer in self.children():
            layers.append(layer)
        return layers

def check_shape(prm):
    return None

def get_best_channels(experiments, in_shape):
    results = experiments.get("results", {})
    channels_results = results.get("channels", {})
    best_channels = None
    best_err = None

    for channels in [16, 32, 64]:
        key = f"channels{channels}"
        err = channels_results.get(key, float("inf"))
        if best_err is None or err < best_err:
            best_err = err
            best_channels = channels

    return best_channels

def train_setup(prm):
    prm = prm.copy()
    prm["batch_size"] = 64
    prm["epochs"] = 1
    prm["lr"] = 0.01
    prm["momentum"] = 0.9
    prm["in_channels"] = 3
    prm["image_size"] = (32, 32)
    prm["channels"] = 32
    device = torch.device("cpu")
    net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    net.train_setup(prm)
    return net, prm

def get_model(in_shape, out_shape, prm):
    best_channels = get_best_channels(prm, in_shape)
    prm["channels"] = best_channels
    prm["dropout"] = 0.2
    prm["in_channels"] = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    prm["image_size"] = (32, 32)
    net, _ = train_setup(prm)
    prm["dropout"] = 0.2
    prm["channels"] = best_channels
    prm["in_channels"] = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    prm["image_size"] = (32, 32)
    return net

def validate_hyperparameters(prm):
    return prm

def get_hyperparameters(prm):
    return supported_hyperparameters()

def get_best_hyperparameters(prm):
    hp = get_hyperparameters(prm)
    return {hp[0]: 0.01, "momentum": 0.9}

def train_setup(prm):
    prm = prm.copy()
    prm["batch_size"] = 64
    prm["epochs"] = 1
    prm["lr"] = 0.01
    prm["momentum"] = 0.9
    prm["in_channels"] = 3
    prm["image_size"] = (32, 32)
    prm["channels"] = 32
    device = torch.device("cpu")
    net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    net.train_setup(prm)
    return net, prm

def get_final_model(in_shape, out_shape, prm):
    prm = prm.copy()
    experiments = {
        "results": {
            "channels32": {
                "val_err": 0.186,
                "train_err": 0.054,
                "params": 500000,
                "throughput": 34.5
            },
            "channels64": {
                "val_err": 0.174,
                "train_err": 0.042,
                "params": 500000,
                "throughput": 36.7
            }
        },
        "best_throughput": 36.7
    }
    best_channels = get_best_channels(experiments, in_shape)
    prm["channels"] = best_channels
    prm["dropout"] = 0.2
    prm["in_channels"] = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    prm["image_size"] = (32, 32)
    prm["best_hyperparameters"] = get_best_hyperparameters(experiments)
    net, _ = train_setup(prm)
    return net