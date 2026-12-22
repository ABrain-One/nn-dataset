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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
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
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out

def check_shape(prm):
    return True

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def train_setup(model, prm):
    model.train_setup(prm)
    return model

def get_learning_rate(model):
    return model.optimizer.param_groups[0]['lr']

def get_momentum(model):
    return model.optimizer.param_groups[0]['momentum']

def get_weight_decay(model):
    return model.optimizer.param_groups[0].get('weight_decay', 0.0)

def get_class_weights(dataset):
    class_counts = [0] * len(dataset.classes)
    for _, labels in dataset:
        for label in labels:
            class_counts[label] += 1
    total_samples = sum(class_counts)
    class_weights = [total_samples / (len(class_counts) * count) for count in class_counts]
    return torch.tensor(class_weights, dtype=torch.float)

def get_optimizer_momentum(model):
    return model.optimizer.param_groups[0]['momentum']

def get_scheduler_step_size(model):
    return int(len(model.train_data) * 0.25) if len(model.train_data) else 0

def get_scheduler_gamma(model):
    return 0.9

def validate_hyperparameters(model, prm):
    if 'weight_decay' in prm and 'weight_decay' not in model.supported_hyperparameters():
        return 'Error: weight_decay is not supported by the model.'
    if 'dropout' in prm and 'dropout' not in model.supported_hyperparameters():
        return 'Error: dropout is not supported by the model.'
    for hp in prm:
        if hp not in model.supported_hyperparameters():
            return f'Error: unknown hyperparameter {hp}.'
    return None

def get_best_hyperparameters(model, prm):
    if validate_hyperparameters(model, prm) is not None:
        return None
    best_acc = 0.0
    best_hp = None
    for dropout in [0.0, 0.1, 0.2, 0.3]:
        for momentum in [0.8, 0.9, 0.95]:
            for weight_decay in [0.0, 0.0005]:
                temp_prm = {**prm, 'dropout': dropout, 'momentum': momentum}
                if weight_decay:
                    temp_prm['weight_decay'] = weight_decay
                model.train_setup(temp_prm)
                model.learn(model.train_data)
                valid_acc = model.evaluate(model.valid_data)
                if valid_acc > best_acc:
                    best_acc = valid_acc
                    best_hp = temp_prm
    return best_hp