import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override instruction
        self.num_classes = out_shape[0]
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(48 * 6 * 6, 1024),
            nn.ReLU(True),
            nn.Linear(1024, self.num_classes)
        )
        self.to(device)

    def build_features(self):
        layers = []
        layers.append(nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(32))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(2, 2))

        layers.append(nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(32))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(2, 2))

        layers.append(nn.Conv2d(32, 48, kernel_size=3, stride=1, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(48))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(2, 2))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def get_archetype():
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005, 'dropout': 0.2}
    device = torch.device('cpu')
    return Net(in_shape, out_shape, prm, device)

def analyze_dataset_properties(dataset):
    # This function is for compatibility with prior datasets analysis.
    # Since the task is limited to CIFAR-10, it should always return True.
    return True

def validate_hyperparameters(trial_prm):
    # Ensure that the trial uses only supported hyperparameters
    for hp_name in trial_prm.keys():
        if hp_name not in supported_hyperparameters():
            return False
    return True

def suggest_hyperparameters(trial_prm):
    # Suggest a set of hyperparameters within the supported range
    # This is a dummy implementation that does not take into account trial_prm
    # and suggests a random set of hyperparameters.
    # A real implementation should consider trial_prm and suggest values
    # that are within the allowed range and that are likely to yield a good model.
    return {
        'lr': 1e-2 * (0.5 + 0.1 * torch.rand(1).item()),
        'momentum': 0.8 + 0.1 * torch.rand(1).item(),
        'weight_decay': 0.0001 + 0.0002 * torch.rand(1).item(),
    }