import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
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

    def summary(self):
        return str(self)

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    def set_learning_rate(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_dropout(self):
        return next(iter(self.classifier.children())).p

    def get_momentum(self):
        return self.optimizer.param_groups[0]['momentum']

    def to_device(self, device):
        self.device = device
        self.to(device)

    def get_total_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_latency(self, input_shape):
        # Estimate latency based on forward pass on CPU
        input_tensor = torch.zeros(1, *input_shape, device='cpu')
        self.eval()
        with torch.no_grad():
            torch.cuda.synchronize()
            start_time = torch.cuda.Event(enable_timing=True)
            end_time = torch.cuda.Event(enable_timing=True)
            start_time.record()
            self(input_tensor)
            end_time.record()
            torch.cuda.synchronize()
            return start_time.elapsed_time(end_time)

    def __str__(self):
        return f'{self.__class__.__name__}(params={self.get_total_params()})'

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_valid_split(dataset, prm):
    total_size = len(dataset)
    train_size = int(total_size * (1 - prm.get('val_split', 0.2)))
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [train_size, total_size - train_size])
    return train_dataset, valid_dataset

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to_device(device)
    model.train_setup(prm)
    return model

def learn(model, train_data, prm):
    model.learn(train_data)
    return model

def get_dropout(model):
    return model.get_dropout()

def get_momentum(model):
    return model.get_momentum()

def evaluate(model, valid_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in valid_loader:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def create_model(in_shape, out_shape, prm):
    return Net(in_shape, out_shape, prm, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

def get_learning_rate(model):
    return model.get_learning_rate()

def set_learning_rate(model, lr):
    model.set_learning_rate(lr)

def get_total_params(model):
    return model.get_total_params()

def get_latency(model, input_shape):
    return model.get_latency(input_shape)

def get_model_complexity(model, input_shape):
    # Estimate MACs using torchinfo
    input_tensor = torch.zeros(1, *input_shape)
    model_info = torchinfo.summary(model, input_tensor, verbose=0)
    return model_info.total_ops.item()

def get_best_hyperparameters(model, train_data, valid_data, prm):
    best_acc = 0.0
    best_hp = {}
    lr_space = torch.optim.lr_scheduler.ReduceLROnPlateau.get_lr_cooldown_values(prm.get('lr', [0.01]))
    momentum_space = prm.get('momentum', [0.8, 0.9, 0.99])

    for lr in lr_space:
        for momentum in momentum_space:
            new_prm = prm.copy()
            new_prm.update({'lr': lr, 'momentum': momentum})
            model = train_setup(model, new_prm)
            train_loader, _ = train_valid_split(train_data, new_prm)
            model = learn(model, train_loader, new_prm)
            acc = evaluate(model, valid_data)
            if acc > best_acc:
                best_acc = acc
                best_hp = new_prm
                best_hp['lr'] = lr
                best_hp['momentum'] = momentum

    return best_hp

def get_best_dropout(model, train_data, valid_data, prm):
    best_acc = 0.0
    best_dropout = 0.0
    dropout_space = prm.get('dropout', [0.0, 0.1, 0.2])

    for dropout in dropout_space:
        new_prm = prm.copy()
        new_prm.update({'dropout': dropout})
        model = create_model(in_shape, out_shape, new_prm)
        model = train_setup(model, new_prm)
        train_loader, _ = train_valid_split(train_data, new_prm)
        model