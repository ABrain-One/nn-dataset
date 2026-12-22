import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        layers += [
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]

        # MobileNetV3 inverted residual blocks
        # Use a simple block to avoid code duplication from the reference implementation
        block = InvertedResidual(32, 32, 1, 2)
        layers += [
            block,
            nn.ReLU(inplace=True),
        ]

        self._last_channels = 32
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}


def check_trace(model, x):
    return torch.jit.trace(model, x)

def check_grad(model, x):
    model.zero_grad()
    x.sum().backward()
    return all(p.grad is not None for p in model.parameters())

def check_script(model, x):
    try:
        return torch.jit.script(model.to('cpu'))
    except Exception as e:
        print(e)
        return None

def check_device(model, x):
    return model.to('cpu').to(x.device)

def check_eval(model, x):
    model.eval()
    with torch.no_grad():
        return model(x)

def check_train(model, x):
    model.train()
    return model(x)

def check_forward(model, x):
    return model.forward(x)

def check_forward_batch(model, x):
    return model.forward([x])


def train_epoch(model, train_loader, optimizer, device):
    model.train()
    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        optimizer.step()

def validate_model(model):
    model.eval()
    x = torch.rand(1, *model.in_shape[1:])
    y = torch.rand(1, model.num_classes)
    model.to_gpu(0)
    model(x)
    model.from_gpu(0)
    return model

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def train_setup(model, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    device = torch.device('cuda:0')
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model.optimizer = optimizer

def train_setup(model, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    device = torch.device('cuda:0')
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model.optimizer = optimizer

def learn(model, train_data):
    train_setup(model, {'lr': 0.01, 'momentum': 0.9})
    train_epoch(model, train_data, model.optimizer, model.device)

def supported_hyperparameters():
    return ['lr', 'momentum']


# Entry point for the model
def train_setup(model, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    device = torch.device('cuda:0')
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model.optimizer = optimizer

def train_epoch(model, train_loader, device):
    model.train()
    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        model.optimizer.step()

def forward(model, x):
    return model(x)

def learn(model, train_data):
    model.train()
    for inputs, labels in train_data:
        inputs = inputs.to(model.device)
        labels = labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        model.optimizer.step()

def supported_hyperparameters():
    return ['lr', 'momentum']


# Edge-friendly training parameters
prm = {'lr': 0.001, 'momentum': 0.9}

# Edge-friendly learning rate
lr = prm.get('lr', 0.001)

# Edge