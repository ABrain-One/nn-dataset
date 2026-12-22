import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def init_weight(self):
        for name, param in self.named_parameters():
            nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='relu')
            
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.residual_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        self.skip_connection = nn.Sequential()
        if in_channels != out_channels or stride != 1:
            self.skip_connection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        out = self.residual_block(x)
        out += self.skip_connection(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, 1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, 1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, 1),
            Block(128, 128, 1),
            Block(128, 256, 1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 256, 1)
        )
        
        self.classifier = nn.Linear(256, num_classes)
        self.to_device()
        self.set_hyperparameters(prm)
        
    def to_device(self):
        self.to(self.device)
        
    def set_hyperparameters(self, prm):
        for k, v in prm.items():
            if k == 'lr':
                self.criteria = (nn.CrossEntropyLoss().to(self.device),)
                for pg in self.parameters():
                    pg.require_grad = True
                self.optimizer = torch.optim.SGD(self.parameters(), lr=v, momentum=0.9)
            elif k == 'momentum':
                self.optimizer = torch.optim.SGD(self.parameters(), lr=0.01, momentum=v)
                
    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to_device()
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
        self._after_create_graph = False
        
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()