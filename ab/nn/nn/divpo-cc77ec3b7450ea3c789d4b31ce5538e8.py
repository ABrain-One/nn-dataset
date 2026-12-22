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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def get_volume(module):
    return sum(p.numel() for p in module.parameters())

def train_setup(model, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    return model, device, torch.optim.lr_scheduler.StepLR(model.optimizer, step_size=1, gamma=0.9)

def train_loop(train_data, model, device):
    model.learn(train_data)
    return model

def analyze_prm(prm):
    return len(prm) == 1 and 'lr' in prm

def get_best_hyperparameter(train_data, model, device, prm):
    if analyze_prm(prm):
        for lr in [0.001, 0.01, 0.05]:
            trial_prm = {'lr': lr}
            new_model = Net(in_shape=(3, 32, 32), out_shape=(10,), device=device, prm=trial_prm)
            if get_volume(new_model) <= 500000:
                new_model = train_loop(train_data, new_model, device)
                return new_model, trial_prm
    return model, prm

def minimum_edge_latency(model, in_shape, out_shape, prm):
    device = torch.device('cpu')
    edge_latency = float('inf')
    for i in range(10):
        edge_latency_i = float('inf')
        for _ in range(5):
            edge_model = Net(in_shape, out_shape, prm, device)
            if get_volume(edge_model) > 500000:
                continue
            edge_model, prm = get_best_hyperparameter(train_data, edge_model, device, prm)
            if edge_latency_i is not None:
                edge_latency_i = edge_latency_i * 0.99
            edge_latency_i = min(edge_latency_i, edge_latency_i)
            if edge_latency_i < edge_latency:
                edge_latency = edge_latency_i
    return edge_latency

def minimum_latency(in_shape, out_shape, prm):
    device = torch.device('cpu')
    edge_latency = minimum_edge_latency(Net(in_shape, out_shape, prm, device), in_shape, out_shape, prm)
    return edge_latency

def bound_hyperparameters(prm, bound):
    return {hp: val for hp, val in prm.items() if val <= bound[hp]}

def train_loop(train_data, model, device):
    return train_loop(train_data, model, device)

def target_latency(in_shape, out_shape, prm):
    bound = {'momentum': 0.9, 'dropout': 0.5}
    prm = bound_hyperparameters(prm, bound)
    latency_budget = minimum_latency(in_shape, out_shape, prm)
    best_model = None
    best_loss = float('inf')

    for _ in range(5):
        model = Net(in_shape, out_shape, prm, device=device)
        model, prm = get_best_hyperparameter(train_data, model, device, prm)
        if model is None or get_volume(model) > 500000:
            continue
        model = train_loop(train_data, model, device)
        if model is not None:
            loss = model.evaluate(valid_data)
            if loss < best_loss:
                best_loss = loss
                best_model = model
    return best_model

def prune_hyperparameters(prm):
    return {hp: val for hp, val in prm.items() if hp not in ['momentum', 'dropout']}

def prune_and_train(in_shape, out_shape, prm):
    prm = prune_hyperparameters(prm)
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device=device)
    model, prm = get_best_hyperparameter(train_data, model, device, prm)
    if model is not None and get_volume(model) <= 500000:
        model = train_loop(train_data, model, device)
    return model

def train_and_evaluate(train_data, valid_data, prm):
    device = torch.device('cpu')
    in_shape = (3, 32, 32)
    out_shape = (10,)
    model = prune_and_train(in_shape, out_shape, prm)
    loss = model.evaluate(valid_data)
    return loss, model

def final_model(train_data, valid_data, prm):
    device = torch.device('cpu')
    in_shape = (3, 32, 32)
    out_shape = (10,)
    final_prm = {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.5}
    model = Net(in_shape, out_shape, final_prm, device=device)
    loss, _ = train_and_evaluate(train_data, valid_data, final_prm)
    return model, loss

def run_task(dataset, prm):
    prm = {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.5}
    prm = bound_hyperparameters(prm, {'momentum': 0.9, 'dropout': 0.5})
    prm = prune_hyperparameters(prm)
    train_data, valid_data = dataset
    target_loss = 1.0
    max