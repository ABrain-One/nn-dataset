import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, train_data, test_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = model.optimizer
    for epoch in range(prm.get('epochs', 10)):
        model.learn(train_data)
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in test_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = correct / total
        print(f'Epoch [{epoch+1}/{prm.get("epochs", 10)}], Accuracy: {accuracy * 100:.2f}%')
    return model

def prune_model(model):
    """
    This function is used to prune the model to ensure it does not exceed the maximum number of parameters.
    """
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    while total_params > 500000:
        # Find the layer with the largest parameter count and remove it
        largest_layer = max(model.classifier, key=lambda layer: sum(p.numel() for p in layer.parameters() if p.requires_grad))
        model.classifier.remove(largest_layer)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model

def get_best_hyperparameters(model, train_data):
    """
    This function is used to find the best learning rate and momentum for the model.
    """
    best_lr, best_momentum, best_loss = None, None, float('inf')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for lr in [0.01, 0.001, 0.0001]:
        for momentum in [0.9, 0.8, 0.7]:
            prm = {'lr': lr, 'momentum': momentum}
            model_copy = copy.deepcopy(model)
            model_copy.train_setup(prm)
            model_copy.to(device)
            optimizer = torch.optim.SGD(model_copy.parameters(), lr=lr, momentum=momentum)
            criterion = nn.CrossEntropyLoss()
            model_copy.train()
            for inputs, labels in train_data:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model_copy(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            if loss < best_loss:
                best_lr, best_momentum, best_loss = lr, momentum, loss
    return {'lr': best_lr, 'momentum': best_momentum}

def get_best_hyperparameters_eager(model, train_data):
    """
    This function is used to find the best learning rate and momentum for the model.
    """
    best_lr, best_momentum, best_loss = None, None, float('inf')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for lr in [0.01, 0.001, 0.0001]:
        for momentum in [0.9, 0.8, 0.7]:
            prm = {'lr': lr, 'momentum': momentum}
            model_copy = copy.deepcopy(model)
            model_copy.train_setup(prm)
            model_copy.to(device)
            optimizer = torch.optim.SGD(model_copy.parameters(), lr=lr, momentum=momentum)
            criterion = nn.CrossEntropyLoss()
            model_copy.train()
            for inputs, labels in train_data:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model_copy(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            if loss < best_loss:
                best_lr, best_momentum, best_loss = lr, momentum, loss
    return {'lr': best_lr, 'momentum': best_momentum}

def create_model(in_shape, out_shape, prm):
    """
    This function is used to create the model.
    """
    key = 'lr'
    best_hyperparameters = get_best_hyperparameters