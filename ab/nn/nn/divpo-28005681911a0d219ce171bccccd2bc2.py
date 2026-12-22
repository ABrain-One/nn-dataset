import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def check_error_first_layer(in_shape, out_shape):
    try:
        prm = {'lr': 0.001, 'momentum': 0.9}
        device = torch.device('cpu')
        model = Net(in_shape, out_shape, prm, device)
        input_data = torch.randn(2, in_shape[1], 32, 32)  # batch x channels x height x width
        model(input_data)
    except Exception as e:
        return str(e)
    return None

def prune_hyperparameters(in_shape, out_shape, prm):
    # Keep only those hyperparameters that are not likely to cause a ValueError
    # after validating the first layer with the given in_shape.
    error = check_error_first_layer(in_shape, out_shape)
    if 'kernel' in error:
        prm = {'lr': prm.get('lr')}
    elif 'padding' in error:
        prm = {'lr': prm.get('lr'), 'momentum': prm.get('momentum')}
    elif 'expected' in error and 'input' in error:
        prm = {'momentum': prm.get('momentum')}
    return prm

def official_hyperparameters(in_shape, out_shape):
    return {'lr': 0.001, 'momentum': 0.9}

def get_suggested_hyperparameters(in_shape, out_shape):
    base_prm = {'lr': 0.001, 'momentum': 0.9}
    return prune_hyperparameters(in_shape, out_shape, base_prm)

def generate_model(in_shape, out_shape, prm):
    prm = get_suggested_hyperparameters(in_shape, out_shape)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}