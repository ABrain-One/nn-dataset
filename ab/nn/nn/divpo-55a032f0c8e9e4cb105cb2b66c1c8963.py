import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(self.in_channels, 32, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128),
            Block(128, 256, stride=2),
            Block(256, 512),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        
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
    
    def __repr__(self):
        return "Simple CNN with 3 blocks (max 500K params)"
    
def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4, shape
    assert shape[1] in {1, 3}, shape[1]

def generate_model(in_shape, out_shape, prm):
    device = 'cpu'
    
    if not isinstance(prm, dict):
        prm = {'lr': prm, 'momentum': 0.9}
    
    if in_shape[1] not in {1, 3}:
        raise ValueError(f"Expected 1 or 3 channels, got {in_shape[1]}")
    
    if not isinstance(prm, dict) or 'lr' not in prm or 'momentum' not in prm:
        raise ValueError("Missing parameters in prm: 'lr' or 'momentum'")
    
    model = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 500000, total_params
    return model