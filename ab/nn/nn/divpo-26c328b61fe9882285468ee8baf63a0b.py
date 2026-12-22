import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.blocks = nn.Sequential(
            Block(64, 64),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=1),
            Block(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, stride=1),
            Block(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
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

def get_flops(model, input_shape):
    flops = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            if isinstance(m, nn.Conv2d):
                flops += m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
    return flops

def get_params(model):
    return sum(p.numel() for p in model.parameters())

def get_model_for_dataset(dataset_name, prm):
    in_shape = (3, 32, 32) if dataset_name == 'cifar10' else (1, 28, 28)
    device = torch.device('cpu')
    model = Net(in_shape, (10,), prm, device)
    return model

def train_setup(model, prm):
    model.train_setup(prm)
    return model

def get_model(dataset_name, prm):
    in_shape = (3, 32, 32) if dataset_name == 'cifar10' else (1, 28, 28)
    device = torch.device('cpu')
    model = Net(in_shape, (10,), prm, device)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_flops_and_params(model, input_shape):
    flops = get_flops(model, input_shape)
    params = get_params(model)
    return flops, params

def supported_hyperparameters():
    return {'lr', 'momentum'}