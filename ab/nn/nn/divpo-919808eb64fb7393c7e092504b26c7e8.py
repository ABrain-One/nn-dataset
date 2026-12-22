import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        
        in_channels = in_shape[1]
        in_channels = in_channels if len(in_shape) == 4 else 3
        self.classifier = nn.Linear(256, out_shape[0])
        self.to(device)
        self._init_weights()
        self.in_shape = in_channels

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.blocks(x)
        x = self.bottleneck(x)
        out = self.classifier(x)
        return out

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

class Hyperparameter:
    def __init__(self, param_name, value):
        self.param_name = param_name
        self.value = value

    def __repr__(self):
        return f"{self.param_name} = {self.value}"

hyperparameters = [
    Hyperparameter("lr", 0.01),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.001),
    Hyperparameter("momentum", 0.0),
    Hyperparameter("lr", 0.001),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.001),
    Hyperparameter("momentum", 0.999),
    Hyperparameter("lr", 0.003),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.003),
    Hyperparameter("momentum", 0.999),
    Hyperparameter("lr", 0.003),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.005),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.005),
    Hyperparameter("momentum", 0.999),
    Hyperparameter("lr", 0.005),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.01),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.01),
    Hyperparameter("momentum", 0.999),
    Hyperparameter("lr", 0.01),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.02),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.02),
    Hyperparameter("momentum", 0.999),
    Hyperparameter("lr", 0.02),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.03),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.03),
    Hyperparameter("momentum", 0.999),
    Hyperparameter("lr", 0.03),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.05),
    Hyperparameter("momentum", 0.9),
    Hyperparameter("lr", 0.05),
    Hyperparameter("momentum", 0.999),
    Hyperparameter("lr", 0.05),
    Hyperparameter("momentum", 0.9)
]