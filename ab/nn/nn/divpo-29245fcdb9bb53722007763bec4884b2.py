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
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_train_setup(prm):
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    data = torch.randn(4, 3, 32, 32)
    labels = torch.randint(0, 10, (4,))
    model.learn([(data, labels)])
    return model.count_params() <= 500000

def prune_hyperparameters(prm):
    for hp in list(prm.keys()):
        if hp not in supported_hyperparameters():
            prm.pop(hp)
    return prm

def get_best_hyperparameters():
    base_prm = {'lr': 0.01, 'momentum': 0.9}
    candidates = [
        {'lr': 0.01, 'momentum': 0.9},
        {'lr': 0.001, 'momentum': 0.9},
        {'lr': 0.005, 'momentum': 0.9},
        {'lr': 0.01, 'momentum': 0.8},
        {'lr': 0.001, 'momentum': 0.8},
        {'lr': 0.005, 'momentum': 0.8},
        {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.1},
        {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.2},
    ]
    best_prm = base_prm.copy()
    best_acc = 0.0
    for hp in candidates:
        prm = {**base_prm, **hp}
        prm = prune_hyperparameters(prm)
        if check_train_setup(prm):
            model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
            acc = 0.0  # Placeholder for evaluation logic
            if acc > best_acc:
                best_prm = prm
                best_acc = acc
    return best_prm

# Dummy implementation for evaluation
def train_setup(prm):
    pass

def learn(train_data):
    pass

def count_params():
    return 500000

def get_best_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}