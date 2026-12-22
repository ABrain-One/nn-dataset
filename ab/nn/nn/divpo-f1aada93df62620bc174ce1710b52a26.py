import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias=False),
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
        self.num_classes = out_shape[0]  # number of target classes
        self.__setattr__('features', self.__class__.__name__)
        self._build_features()
        self.classifier = nn.Linear(self.last_channels, self.num_classes)
        self._set_training_attrs(prm)
    
    def _build_features(self):
        self.features = nn.Sequential(
            Block(self.in_channels, 32, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten()
        )
        self.last_channels = 256 * 6 * 6
    
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
    
    def _set_training_attrs(self, prm):
        for k, v in self.features.state_dict().items():
            if 'running' in k:
                v.copy_(v)
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )
    
    def train_setup(self, prm):
        self._set_training_attrs(prm)
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
    
    def __setattr__(self, name, value):
        if name == 'classifier' and isinstance(value, nn.Linear):
            value = nn.Linear(value.in_features, self.num_classes)
        super().__setattr__(name, value)
    
    def __getstate__(self):
        d = super().__getstate__()
        return {k: v for k, v in d.items() if k not in {'_slow_fast_gru', '__cached_x'}}

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4
    assert shape[1] in {1, 3}

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 500000
    return model