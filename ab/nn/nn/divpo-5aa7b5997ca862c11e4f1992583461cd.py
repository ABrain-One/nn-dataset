import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.device = device
        self.to(device)
        self.use_dropout = False
        self.dropout_value = 0.5
        self.learning_rate = prm['lr'] if 'lr' in prm else 0.01
        self.momentum = prm['momentum'] if 'momentum' in prm else 0.9
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters_strict(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters_extra(self):
        return set()

    def make_joint(self):
        return self

    def get_memory_breakpoint(self):
        return 500000000

    def get_flops_breakpoint(self):
        return 50000000

    def get_hyperparameters(self):
        return {'lr': 0.01, 'momentum': 0.9}

    def get_hyperparameters_extra(self):
        return {'lr': 0.01, 'momentum': 0.9}

    def get_hyperparameters_strict(self):
        return {'lr': 0.01, 'momentum': 0.9}

    def get_strict_hyperparameters(self):
        return {'lr': 0.01, 'momentum': 0.9}

    def get_strict_hyperparameters_extra(self):
        return {'lr': 0.01, 'momentum': 0.9}

    def get_strict_hyperparameters_extra(self):
        return {'lr': 0.01, 'momentum': 0.9}