import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
        )
        self.blocks = nn.Sequential(
            Block(128, 128),
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256),
            Block(256, 256),
            Block(256, 256),
            Block(256, 256),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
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
            self.optimizer.step()

def prm_to_dict(prm):
    return {
        'lr': prm.get('learning_rate', 0.01),
        'momentum': prm.get('momentum', 0.9),
        'weight_decay': prm.get('weight_decay', 0.0),
    }

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm_to_dict(prm))
    model.to(device)
    return model

def learn(model, train_data):
    model.learn(train_data)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model(in_shape, out_shape, prm):
    prm = prm_to_dict(prm)
    class_count = out_shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model.to(device)
    return model

def check_hyperparameters(hyperparameters):
    for hp in hyperparameters:
        assert hp in supported_hyperparameters(), f"Invalid hyperparameter: {hp}"

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model(in_shape, out_shape, prm):
    prm = prm_to_dict(prm)
    class_count = out_shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model.to(device)
    return model

def check_hyperparameters(hyperparameters):
    for hp in hyperparameters:
        assert hp in supported_hyperparameters(), f"Invalid hyperparameter: {hp}"

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model(in_shape, out_shape, prm):
    prm = prm_to_dict(prm)
    class_count = out_shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model.to(device)
    return model

def check_hyperparameters(hyperparameters):
    for hp in hyperparameters:
        assert hp in supported_hyperparameters(), f"Invalid hyperparameter: {hp}"

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model(in_shape, out_shape, prm):
    prm = prm_to_dict(prm)
    class_count = out_shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model.to(device)
    return model

def check_hyperparameters(hyperparameters):
    for hp in hyperparameters:
        assert hp in supported_hyperparameters(), f"Invalid hyperparameter: {hp}"

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model(in_shape, out_shape, prm):
    prm = prm_to_dict(prm)
    class_count = out_shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model.to(device)
    return model

def check_hyperparameters(hyperparameters):
    for hp in hyperparameters:
        assert hp in supported_