import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # handle input shape as (batch, channels, height, width)
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(self.in_channels, 32, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)
        
        self._set_training_attrs(prm)
    
    def _set_training_attrs(self, prm):
        self.use_bn_momentum = prm is not None and 'momentum' in prm
    
    def _create_criterion(self):
        return nn.CrossEntropyLoss()
    
    def _create_optimizer(self, prm):
        params = self.parameters()
        lr = prm['lr'] if 'lr' in prm else 0.01
        momentum = prm['momentum'] if 'momentum' in prm else 0.9
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=0.0005)
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = self._create_criterion()
        self.optimizer = self._create_optimizer(prm)
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.forward(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()