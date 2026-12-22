import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels),
            ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 64, 1, 2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 128, 1, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self.learning_rate = prm.get('lr', 0.01)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
        self.criteria = nn.CrossEntropyLoss().to(self.device)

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

    def supported_hyperparameters(self):
        return ['lr', 'momentum']

    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']
    def supported_hyperparameters(self):
        return ['lr', 'momentum']