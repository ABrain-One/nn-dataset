import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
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
            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(inplace=True)
        )
        
        self.classifier = nn.Linear(512, self.num_classes)
        
        self.to(device)
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = None
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'] if 'lr' in prm else 0.01,
            momentum=prm['momentum'] if 'momentum' in prm else 0.9,
            weight_decay=prm.get('weight_decay', 0)
        )
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
        
    def __repr__(self):
        return "SimpleCNN"

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4
    assert shape[1] in {1, 3}

def generate_model(in_shape, out_shape):
    check_shape(in_shape)
    class SimpleCNN(Net):
        def __init__(self, in_shape, out_shape, prm, device):
            super(SimpleCNN, self).__init__(in_shape, out_shape, prm, device)
            self._build(in_shape, out_shape)
        
        def _build(self, in_shape, out_shape):
            self._modules['features'] = nn.Sequential(
                Block(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
                Block(32, 64, kernel_size=3, stride=2, padding=1),
                Block(64, 128, kernel_size=3, stride=2, padding=1),
                Block(128, 256, kernel_size=3, stride=2, padding=1),
                nn.AdaptiveAvgPool2d((6, 6)),
                nn.Flatten(),
                nn.Linear(256 * 6 * 6, 512),
                nn.ReLU(inplace=True)
            )
            self.classifier = nn.Linear(512, self.num_classes)
        
        def forward(self, x):
            return Net.forward(self, x)
    
    imp: str = '''
    class Block(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
            super(Block, self).__init__();
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding);
            self.bn = nn.BatchNorm2d(out_channels);
            self.relu = nn.ReLU(inplace=True);
        
        def forward(self, x):
            x = self.conv(x);
            x = self.bn(x);
            x = self.relu(x);
            return x;
    '''
    return SimpleCNN(in_shape, out_shape, None, None), imp