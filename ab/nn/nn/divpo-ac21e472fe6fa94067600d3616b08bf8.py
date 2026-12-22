import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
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
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adapt to the input format
        self.num_classes = out_shape[0]
        
        self.features = nn.Sequential(
            Block(self.in_channels, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=2),
            Block(128, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 512, stride=2),
            Block(512, 512),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        
        self.criteria = nn.CrossEntropyLoss()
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
            momentum=prm.get('momentum', 0.9)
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
        return "Net(in_channels={}, num_classes={}".format(self.in_channels, self.num_classes)

def check_shapes_and_types(model, data):
    assert isinstance(model, Net)
    assert isinstance(data, torch.Tensor)
    assert data.dim() == 4
    assert data.shape[1] in {1, 3}
    
    batch, channels, height, width = data.shape
    prm = {'lr': 0.01, 'momentum': 0.9}
    device = torch.device('cpu')
    
    model.train_setup(prm)
    model.features[0].weight.data.fill_(0.5)
    
    model(data)
    
    assert isinstance(model.optimizer, torch.optim.SGD)
    assert len(model.optimizer.state) == 1
    
    for v in model.parameters():
        assert v.requires_grad
        assert v.dtype in {torch.float32, torch.float64}
    
    assert list(model.features[0].weight.data) == [0.5]

def supported_hyperparameters():
    return {'lr', 'momentum'}