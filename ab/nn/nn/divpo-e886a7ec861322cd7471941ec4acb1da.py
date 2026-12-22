import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net.optimizer, device

def get_input_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def analyze_dataset(dataset, num_samples=5000):
    in_shape = dataset[0][0].shape
    channels_first = len(in_shape) == 4 and in_shape[1] == 3
    return in_shape if channels_first else (3,) + in_shape[1:]

def learn_rate(prm):
    return prm.get('lr', 0.01)

def momentum(prm):
    return prm.get('momentum', 0.9)

def get_hyperparameters():
    return {'lr', 'momentum'}

def design_model(in_shape, out_shape, prm):
    in_channels = get_input_channels(in_shape)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['lr'] = learn_rate(prm)
    prm['momentum'] = momentum(prm)
    return model, analyze_dataset(None), get_hyperparameters()

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def is_edge_friendly(model):
    return count_params(model) <= 500000

def get_unique_hyperparameters(existing_hyperparameters):
    all_hyperparameters = {'lr', 'momentum'}
    return all_hyperparameters - existing_hyperparameters

def select_hyperparameters(prm, allowed_hyperparameters):
    selected_hyperparameters = {}
    for hp in allowed_hyperparameters:
        if hp in prm:
            selected_hyperparameters[hp] = prm[hp]
    return selected_hyperparameters

def run_training_loop(model, dataset, prm):
    optimizer, device = train_setup(model, prm)
    model.learn(dataset)
    return model, optimizer, device

def run_evaluation_loop(model, dataset):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataset:
            images, labels = images.to(model.device), labels.to(model.device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_and_evaluate(dataset, prm):
    model, in_shape, allowed_hyperparameters = design_model(in_shape, out_shape, prm)
    if not is_edge_friendly(model):
        return None, None, None
    selected_hyperparameters = select_hyperparameters(prm, allowed_hyperparameters)
    try:
        model, optimizer, device = run_training_loop(model, dataset, selected_hyperparameters)
        accuracy = run_evaluation_loop(model, dataset)
        return model, optimizer, accuracy
    except RuntimeError:
        return None, None, None

def get_best_hyperparameters(dataset, prm):
    best_accuracy = 0.0
    best_model = None
    best_optimizer = None
    allowed_hyperparameters = get_unique_hyperparameters(supported_hyperparameters())
    for hp_set in allowed_hyperparameters:
        new_prm = {**prm, **hp_set}
        model, optimizer, accuracy = train_and_evaluate(dataset, new_prm)
        if accuracy is not None and accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_optimizer = optimizer
    return best_model, best_optimizer, best_accuracy

out_shape = torch.tensor([10])
in_shape = torch.tensor([3, 32, 32])
prm = {'lr': 0.01, 'momentum': 0.9}
best_model, best_optimizer, best_accuracy = get_best_hyperparameters(None, prm)
print("Best Accuracy:", best_accuracy)