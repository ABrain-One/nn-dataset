import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Dropout(p=prm.get('dropout', 0.3)),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.Dropout(p=prm.get('dropout', 0.3)),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.Dropout(p=prm.get('dropout', 0.3))
        )
        self.block1 = self._make_layer(128, 256, 2, 1)
        self.block2 = self._make_layer(256, 512, 2, 1)
        self.block3 = self._make_layer(512, 512, 2, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def check_shape(in_shape):
    return len(in_shape) == 4 and in_shape[1] in [1, 3]

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_for_one_epoch(model, criterion, optimizer, dataloader):
    model.train()
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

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

def get_best_hyperparameters(prm):
    best_loss = float('inf')
    best_hp = {}

    # Define a search space around the given hyperparameters
    search_space = {
        'lr': [prm.get('lr', 0.01) * 0.9, prm.get('lr', 0.01) * 1.1],
        'momentum': [prm.get('momentum', 0.9) * 0.9, prm.get('momentum', 0.9) * 1.1],
        'weight_decay': [prm.get('weight_decay', 0.0) * 0.9, prm.get('weight_decay', 0.0) * 1.1]
    }

    # Try a number of random combinations of hyperparameters
    for _ in range(100):
        trial_hp = {
            key: torch.FloatTensor(1).uniform_(low[0], high[0]).item()
            for key, (low, high) in search_space.items()
        }
        trial_hp['lr'] = max(trial_hp['lr'], 0.0001)  # prevent division by zero
        trial_hp['weight_decay'] = max(trial_hp['weight_decay'], 0.0)

        # Train the model with the trial hyperparameters
        model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=trial_hp, device=torch.device('cpu'))
        optimizer = model.optimizer
        criterion = model.criteria[0]
        train_for_one_epoch(model, criterion, optimizer, train_data)

        # Evaluate the model
        valid_loss = float('inf')
        for inputs, labels in valid_data:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            valid_loss = min(valid_loss, loss.item())

        # Update the best hyperparameters if this trial was better
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_hp = trial_hp

    return best_hp

def prune_weights(model, thr):
    pruned = []
    for name, param in model.named_parameters():
        if param.requires_grad and param.abs().sum() < thr:
            param.requires_grad = False
            pruned.append(name)
    return pruned

def train_one_epoch(model, criterion, optimizer, data_loader):
    model.train()
    for inputs, targets in data_loader:
        inputs,