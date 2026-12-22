import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, act=True):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)]
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.layer = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self._modules = {'stem': None, 'features': None}  # Do NOT use this. Define blocks in __init__ instead.
        
        # Anchor layer, no explicit input size, keeping it dynamic
        self.stem = Block(in_channels, 64, kernel_size=3, stride=1, padding=1, act=True)
        
        # Primary block arrangement
        self.features = nn.Sequential(
            Block(64, 64, kernel_size=3, stride=1, padding=1, act=True),
            Block(64, 128, kernel_size=4, stride=2, padding=1, act=True),
            Block(128, 128, kernel_size=3, stride=1, padding=1, act=True),
            Block(128, 256, kernel_size=4, stride=2, padding=1, act=True),
            Block(256, 256, kernel_size=3, stride=1, padding=1, act=True),
            Block(256, 512, kernel_size=4, stride=2, padding=1, act=True),
            Block(512, 512, kernel_size=3, stride=1, padding=1, act=True)
        )
        
        # Final adaptive pool + dropout (if prm has a dropout value)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5)) if prm.get('dropout', 0.5) > 0 else None
        
        # Classifier
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)
        
    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.adaptive_pool(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
    
    def __repr__(self):
        return "Tiny EfficientNet-like model"

def check_shape(shape):
    return len(shape) == 2 and shape[0] > 0 and shape[1] in {1, 3}