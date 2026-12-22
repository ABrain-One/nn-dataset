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
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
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
            self.optimizer.step()

def check_shape(prm):
    return (1, 3, 32, 32)

def get_equivalent_params(prm):
    return sum(p.numel() for p in Net(check_shape(prm), (10,), prm, torch.device('cpu')._get_device_index('cuda', optional=True)).parameters())

def prune_hyperparameters(prm, allowed_hp):
    return {k: v for k, v in prm.items() if k in allowed_hp}

def train_setup(net, prm):
    pruned_hp = prune_hyperparameters(prm, supported_hyperparameters())
    net.train_setup(pruned_hp)
    return pruned_hp, net

def get_model(in_shape, out_shape, prm):
    prm = prune_hyperparameters(prm, supported_hyperparameters())
    total_params = get_equivalent_params(prm)
    net = Net(in_shape, out_shape, prm, torch.device('cuda' if prm.get('gpu', False) else 'cpu'))
    assert sum(p.numel() for p in net.parameters()) <= total_params
    return train_setup(net, prm)[1]

def supported_hyperparameters():
    return {'lr', 'momentum'}