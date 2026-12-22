import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # Pointwise
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # Follow the given input pattern
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 64, 2, 2),
            InvertedResidual(64, 64, 1, 2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, num_classes)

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

    def forward(self, x):
        x = self.features(x)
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

    def supported_hyperparameters():
        return {'lr', 'momentum'}