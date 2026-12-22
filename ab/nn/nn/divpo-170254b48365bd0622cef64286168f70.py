import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, downscale=False):
        super().__init__()
        self.downscale = downscale
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
    def forward(self, x):
        x = self.block(x)
        if self.downscale:
            x = nn.functional.avg_pool2d(x, 2)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.2)
        
        layers = [
            nn.Conv2d(self.in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            Block(32, 32),
            Block(32, 32),
            Block(32, 32),
            Block(32, 32, downscale=True),
            
            Block(32, 64, groups=32),
            Block(64, 64),
            Block(64, 64),
            Block(64, 64, downscale=True),
            
            Block(64, 128, groups=64),
            Block(128, 128),
            Block(128, 128),
            Block(128, 128, downscale=True),
            
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(128, self.num_classes)
        ]
        
        self.features = nn.Sequential(*layers)
        
    def forward(self, x):
        x = self.features(x)
        return x
    
    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)
        
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()