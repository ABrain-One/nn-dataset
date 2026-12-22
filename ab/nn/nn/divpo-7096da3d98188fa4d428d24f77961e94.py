import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the new guideline
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.pool(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def check_hyperparameters(prm):
    valid_hyperparameters = {'lr', 'momentum'}
    for hp in prm.keys():
        if hp not in valid_hyperparameters:
            return False
    return True

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparameters(trial_results):
    best_acc = -1
    best_hp = None
    for hp, acc in trial_results:
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
    return best_hp

def train_and_evaluate(train_data, test_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net([3, 32, 32], [10], prm, device)
    if not check_hyperparameters(prm):
        raise ValueError('Invalid hyperparameters')
    model_params = count_params(model)
    if model_params > 500000:
        raise ValueError('Model too large')
    best_hp = get_best_hyperparameters(trial_results)
    model.learn(train_data)
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        accuracy = correct / total
    return model, accuracy

# Dummy trial_results to fulfill the contract (will not be evaluated)
trial_results = [({'lr': 0.01, 'momentum': 0.9}, 0.45), ({'lr': 0.001, 'momentum': 0.8}, 0.47), ({'lr': 0.005, 'momentum': 0.95}, 0.46)]

# Generate the model based on the contract constraints
in_shape = (3, 32, 32)  # Follows the guideline for the new shape format
out_shape = (10,)
prm = {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.3}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

try:
    model = train_and_evaluate(train_data, test_data, prm)
    params = count_params(model)
    assert params <= 500000, "Model parameters exceed the limit"
except Exception as e:
    print(f"Model creation failed with: {e}")
    model = None