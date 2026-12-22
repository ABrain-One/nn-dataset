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
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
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
            Block(32, 32, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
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


def check_trace(model, x):
    model_traced = torch.jit.trace(model, x, check_trace=True)
    return model_traced

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.device = device
    return model, device

def train(model, train_data, prm):
    model, device = train_setup(model, prm)
    model.learn(train_data)
    return model

def get_model(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    num_classes = out_shape[0]
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
    }
    if in_channels == 3:
        prm['lr'] = 0.001
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model = train(model, [], prm)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}


def prm_filter(prm):
    for key in list(prm.keys()):
        if key not in supported_hyperparameters():
            prm.pop(key, None)
    return prm

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0.9
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0.9
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0.9
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0.9
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0.9
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0.9
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0.9
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0.9
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_best_hyperparameters(prm):
    prm = prm_filter(prm)
    prm_copy = prm.copy()
    prm_copy['momentum'] = 0