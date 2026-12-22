import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super(InvertedResidual, self).__init__()
        self.residual = stride == 1 and in_channels == out_channels

        hidden_dim = in_channels * expansion
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.residual:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.02)
        self.momentum = prm.get('momentum', 0.9)

        self.build_features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.inverted_residuals = InvertedResidual(32, 32, 2, 6)
        self.final_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Linear(32, self.num_classes)

        self.param_count = parameter_count(self)

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def forward(self, x):
        x = self.build_features(x)
        x = self.inverted_residuals(x)
        x = self.final_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=prm['lr'], momentum=prm['momentum'])
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3);
            self.optimizer.step()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def parameter_count(model, raw=False):
    n_params = model.supported_hyperparameters()
    if raw:
        return n_params
    else:
        return sum([p.numel() for p in model.parameters()])

def supported_hyperparameters():
    return {'lr', 'momentum'}