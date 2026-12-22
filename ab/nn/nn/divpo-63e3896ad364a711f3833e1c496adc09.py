import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, groups=16, bias=False),
            nn.Conv2d(32, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, groups=64, bias=False),
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256 // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256 // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256 // 2, 512 // 4, kernel_size=3, stride=1, padding=1, groups=512 // 4, bias=False),
            nn.Conv2d(512 // 4, 512 // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(512 // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(512 // 4, 1024 // 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(1024 // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024 // 8, 2048 // 16, kernel_size=3, stride=1, padding=1, groups=2048 // 16, bias=False),
            nn.Conv2d(2048 // 16, 2048 // 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(2048 // 16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2048 // 16, out_shape[0])

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=self.learning_rate, 
            momentum=self.momentum
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            preds = self(inputs)
            loss = self.criteria(preds, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()