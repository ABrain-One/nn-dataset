import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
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
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def evaluate(self, data_loader):
        self.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_valid_split(data_obj, prm):
    return data_obj.random_split(
        [int(0.8 * len(data_obj)), int(0.2 * len(data_obj))],
        torch.Generator().manual_seed(42)
    )

def train_setup(model, prm):
    model.train_setup(prm)
    optimizer = model.optimizer
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    return optimizer, scheduler

def learn(model, train_data, prm):
    model.learn(train_data)
    return model

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model._metadata = {'weight_count': model.get_weight_count()}
    return model

def get_best_hyperparameters(trial_results):
    lr = max(trial_results, key=lambda x: trial_results[x]['val_acc']).get('lr', 0.01)
    momentum = max(trial_results, key=lambda x: trial_results[x]['val_acc']).get('momentum', 0.9)
    return {'lr': lr, 'momentum': momentum}

def get_hyperparameter_space():
    return {'lr': hp.uniform('lr', 0.001, 0.05), 'momentum': hp.uniform('momentum', 0.8, 0.999)}

def get_weighted_average(trial_results):
    total = sum(result['count'] for result in trial_results.values())
    weighted_avg = sum(result['val_acc'] * (result['count'] / total) for result in trial_results.values())
    return weighted_avg

def get_weighted_accuracy(trial_results):
    total = sum(result['count'] for result in trial_results.values())
    weighted_acc = sum(result['val_acc'] * (result['count'] / total) for result in trial_results.values())
    return weighted_acc

def get_weighted_loss(trial_results):
    total = sum(result['count'] for result in trial_results.values())
    weighted_loss = sum(result['val_loss'] * (result['count'] / total) for result in trial_results.values())
    return weighted_loss

def get_weighted_complexity(trial_results):
    total = sum(result['count'] for result in trial_results.values())
    weighted_complexity = sum(result['complexity'] * (result['count'] / total) for result in trial_results.values())
    return weighted_complexity

def get_weighted_latency(trial_results):
    total = sum(result['count'] for result in trial_results.values())
    weighted_latency = sum(result['latency'] * (result['count'] / total) for result in trial_results.values())
    return weighted_latency

def get_weighted_params(trial_results):
    total = sum(result['count'] for result in trial_results.values())
    weighted_params = sum(result['params'] * (result['count'] / total) for result in trial_results.values())
    return weighted_params

def get_weighted_accuracy_with_penalty(trial_results, weight_decay, dropout):
    total = sum(result['count'] for result in trial_results.values())
    weighted_acc = sum(result['val_acc'] * (result['count'] / total) for result in trial_results.values())
    penalty = weight_decay * dropout
    weighted_acc_with_penalty = weighted_acc - penalty