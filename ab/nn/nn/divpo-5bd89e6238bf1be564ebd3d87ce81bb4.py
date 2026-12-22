import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.norm = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes),
        )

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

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