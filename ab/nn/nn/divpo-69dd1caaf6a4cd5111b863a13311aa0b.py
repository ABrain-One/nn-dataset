import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = int(out_shape[0])
        
        self.features = nn.Sequential(
            Block(self.in_channels, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128),
            nn.MaxPool2d(2, 2),
            Block(128, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 512),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = None
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
            
    def __add__(self, other):
        return sum(p.data for p in self.parameters()) + sum(p.data for p in other.parameters())
    
    def __radd__(self, other):
        return self.__add__(other)

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4
    assert shape[1] in {1, 3}
    assert all(isinstance(s, int) and s > 0 for s in shape[2:])

def validate_prm(prm):
    assert isinstance(prm, dict)
    assert all(isinstance(k, str) for k in prm.keys())
    assert all(isinstance(v, (int, float)) for v in prm.values())

def create_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    validate_prm(prm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count <= 500000, param_count
    return model