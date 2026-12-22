import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 64, kernel_size=3, stride=2, padding=1),
            Block(64, 128, kernel_size=3, stride=2, padding=1),
            Block(128, 256, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )
        self.classifier = nn.Linear(512, self.num_classes)
        
        self._set_training_attrs(prm)
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def _set_training_attrs(self, prm):
        for key, value in prm.items():
            if key == 'lr':
                self.learning_rate = value
            elif key == 'momentum':
                self.momentum = value
        
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
    
    def train_setup(self, prm):
        self.to(self.device)
        self._set_training_attrs(prm)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate if 'lr' in prm else 0.01,
            momentum=self.momentum if 'momentum' in prm else 0.9,
        )
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __repr__(self):
        return "SimpleCNN"
    def __sizeof__(self):
        return len(self.features)
    def __len__(self):
        return len(self.features)
    def __del__(self):
        super().__del__()