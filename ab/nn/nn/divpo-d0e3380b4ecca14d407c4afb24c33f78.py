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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.fc1 = nn.Linear(32 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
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

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def learn_rate_to_config(lr):
    return {'lr': lr}

def edge_config():
    return {'lr': 0.01}

def get_best_hyperparams(train_data, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    dropout = prm.get('dropout', 0.5)

    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum
    )
    model.criteria = [nn.CrossEntropyLoss()]
    model.to(torch.device('cpu'))

    # Try different learning rates to find the best one
    best_loss = float('inf')
    for _ in range(10):
        for inputs, labels in train_data:
            model.train()
            model.optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.criteria[0](outputs, labels)
            loss.backward()
            model.optimizer.step()

        # Save the best learning rate
        if loss < best_loss:
            best_loss = loss
            best_lr = lr

    return learn_rate_to_config(best_lr)

def prm_to_config(prm):
    config = {}
    if 'dropout' in prm:
        config['dropout'] = prm['dropout']
    if 'momentum' in prm:
        config['momentum'] = prm['momentum']
    return config

def train_setup(model, in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    config = prm_to_config(prm)
    best_hyperparams = get_best_hyperparams(train_data, config)
    model.to(device)
    return model, best_hyperparams

def get_edge_config():
    return edge_config()

def get_best_hyperparams(train_data, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    dropout = prm.get('dropout', 0.5)

    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum
    )
    model.criteria = [nn.CrossEntropyLoss()]
    model.to(torch.device('cpu'))

    # Try different learning rates to find the best one
    best_loss = float('inf')
    for _ in range(10):
        for inputs, labels in train_data:
            model.train()
            model.optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.criteria[0](outputs, labels)
            loss.backward()
            model.optimizer.step()

        # Save the best learning rate
        if loss < best_loss:
            best_loss = loss
            best_lr = lr

    return learn_rate_to_config(best_lr)

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout'}

def get_best_hyperparams(train_data, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    dropout = prm.get('dropout', 0.5)

    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum
    )
    model.criteria = [nn.CrossEntropyLoss()]
    model.to(torch.device('cpu'))

    # Try different learning rates to find the best one
    best_loss = float('inf')
    for _ in range(10):
        for inputs, labels in train_data:
            model.train()
            model.optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.criteria[0](outputs, labels)
            loss.backward()
            model.optimizer.step()

        # Save the best learning rate
        if loss < best_loss:
            best_loss = loss
            best_lr = lr

    return learn_rate_to_config(best_lr)

def learn_rate_to_config(lr):
    return {'lr': lr}

def edge_config():
    return {'lr': 0.01}

def prm_to_config(prm):
    config = {}
    if 'dropout' in prm:
        config['dropout'] = prm['dropout']
    if 'momentum' in prm:
        config['momentum'] = prm['momentum']
    return config

def train_setup(model, in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    config = prm_to_config(prm)
    best_hyper