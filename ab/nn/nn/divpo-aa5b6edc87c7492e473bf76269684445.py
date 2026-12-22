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
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.num_classes)
        )
        
        self.to(device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self.configure_optimizers(prm)
        
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (self.criterion.to(self.device),)
        self.optimizer = self.configure_optimizers(prm)
    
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
    
    def configure_optimizers(self, prm):
        return torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.001)
        )

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def validate_hyperparameters(prm):
    valid_prm = {'lr': 0.01, 'momentum': 0.9}
    for hp in prm:
        if hp not in valid_prm:
            raise ValueError(f"Invalid hyperparameter: {hp}")
        valid_prm[hp] = prm[hp]
    return valid_prm

def get_best_hyperparams(trial):
    if trial is None:
        return {'lr': 0.01, 'momentum': 0.9}
    return trial.suggest_categorical('lr', [0.001, 0.01, 0.03])

def get_best_value(trial):
    return 0.9

def train_loop(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prm = validate_hyperparameters(prm)
    best_value = get_best_value(None)
    best_model = None
    
    for trial_id in range(10):
        trial_prm = prm.copy()
        trial_prm.update(get_best_hyperparams(None if trial_id == 0 else None))
        
        model = Net(
            in_shape=(3, 32, 32),
            out_shape=(10,),
            prm=trial_prm,
            device=device
        )
        model.to(device)
        
        optimizer = model.configure_optimizers(trial_prm)
        model.train()
        
        for epoch in range(3):
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = model.criteria[0](outputs, labels)
                loss.backward()
                optimizer.step()
        
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        value = correct / total
        print(f"Trial {trial_id}: Value = {value}")
        
        if value > best_value:
            best_value = value
            best_model = model
    
    return best_model

def get_model_specs():
    prm = {'lr': 0.01, 'momentum': 0.9}
    best_model = train_loop(prm)
    return {
        'params': count_parameters(best_model),
        'shape': [32, 32, 3]
    }

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(
        in_shape=[32, 32, 3],
        out_shape=[10,],
        prm=prm,
        device=device
    )
    return model, prm

def train_setup_with_data(prm, train_data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(
        in_shape=[32, 32, 3],
        out_shape=[10,],
        prm=prm,
        device=device
    )
    model.train_setup(prm)
    model.learn(train_data)
    return model, prm

# Generate the complete model structure below

import torch
import torch.nn as nn

# Required functions and their implementations from above

supported_hyperparameters = {
    'lr',
    'momentum'
}

Net = Net

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Generate the complete model structure below

def get_best_hyperparams(trial):
    if trial is None:
        return {'lr': 0.01, 'momentum': 0.9}
    return {
        'lr': trial.suggest_categorical('lr', [0.001, 0.01, 0.03]),
        'momentum': trial.suggest_uniform('momentum', 0.8, 0.99)
    }

def get_best_value(trial):
    if trial is None:
        return 0.9
    return trial.best_value

def train_loop(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prm = validate_hyperparameters(prm)
    best_value = get_best_value(None)
    best_model = None
    
    for trial_id in range(10):
        trial_prm = prm.copy()
        trial_prm.update(get_best_hyperparams(None if trial_id == 0 else None))