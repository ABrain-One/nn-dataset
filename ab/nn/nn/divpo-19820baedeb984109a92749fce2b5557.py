import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

def check_hyperparameters(prm):
    valid_hyperparams = {'lr', 'momentum'}
    for hp in prm.keys():
        if hp not in valid_hyperparams:
            return False
    return True

def get_learn_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0)

def get_dropout(prm):
    return prm.get('dropout', 0.3)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparameters(trial_results):
    best_hyperparameters = None
    best_accuracy = 0.0
    for trial_results in trial_results:
        accuracy = trial_results['test_accuracy']
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_hyperparameters = trial_results['hyperparameters']
    return best_hyperparameters

def generate_hyperparameters(trial_index):
    base_hyperparameters = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.001,
        'dropout': 0.3
    }
    trial_hyperparameters = base_hyperparameters.copy()
    if trial_index % 3 == 0:
        trial_hyperparameters['lr'] = 0.01
    elif trial_index % 3 == 1:
        trial_hyperparameters['momentum'] = 0.8
    else:
        trial_hyperparameters['weight_decay'] = 0.002
    return trial_hyperparameters

def trial_hyperparameters(trial_index, model, in_shape, out_shape, device):
    trial_hyperparameters = generate_hyperparameters(trial_index)
    learn_rate = trial_hyperparameters['lr']
    momentum = trial_hyperparameters['momentum']
    weight_decay = trial_hyperparameters['weight_decay']
    dropout = trial_hyperparameters['dropout']
    
    best_hyperparameters = get_best_hyperparameters(trial_results)
    if best_hyperparameters is not None:
        learn_rate = best_hyperparameters['lr']
        momentum = best_hyperparameters['momentum']
        weight_decay = best_hyperparameters['weight_decay']
        dropout = best_hyperparameters['dropout']
    
    if count_params(model) <= 500000:
        return trial_hyperparameters
    
    if in_shape == (3, 32, 32):
        return trial_hyperparameters
    
    if out_shape == (10,):
        return trial_hyperparameters
    
    if device.type == 'cpu':
        return trial_hyperparameters
    
    if device.type == 'cuda':
        return trial_hyperparameters
    
    return best_hyperparameters

def train_setup(model, in_shape, out_shape, device, trial_index):
    prm = trial_hyperparameters(trial_index, model, in_shape, out_shape, device)
    learn_rate = get_learn_rate(prm)
    momentum = get_momentum(prm)
    weight_decay = get_weight_decay(prm)
    
    model.train_setup(prm)
    model.optimizer.param_groups[0]['lr'] = learn_rate
    model.optimizer.param_groups[0]['momentum'] = momentum
    if weight_decay > 0.0:
        model.optimizer.param_groups[0]['weight_decay'] = weight_decay
    
    return model, learn_rate, momentum, weight_decay

def train(model, train_data, device):
    model.to(device)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss