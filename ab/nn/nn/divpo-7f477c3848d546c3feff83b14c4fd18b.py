import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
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
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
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

    def forward(self, x):
        x = self.features(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
    
    def _set_training_attrs(self, prm):
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def __repr__(self):
        return f'Net({self.in_channels} -> {self.num_classes} classes)'

def check_shape(shape):
    assert len(shape) == 4, 'expected (N, C, H, W), but got ' + str(shape)
    assert shape[1] in {1, 3}, 'RGB images expected'

def validate_shape(in_shape):
    check_shape(in_shape)
    if in_shape[1] == 1:
        in_shape[1] = 3
    return in_shape

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def create_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    prm = prm or {}
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    in_shape = validate_shape(in_shape)
    model = Net(in_shape, out_shape, prm, device)
    _size = get_model__size(model)
    assert _size <= 500000, f'Total params {_size} exceeds limit of 500K'
    return model