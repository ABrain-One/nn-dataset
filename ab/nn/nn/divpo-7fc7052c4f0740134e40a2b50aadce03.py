import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        self.features = nn.Sequential(
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256),
            Block(256, 256),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        self._set_dtype(prm.get('dtype', torch.float32))
        self._set_training_mode(prm.get('train_mode', False))

    def _set_dtype(self, dtype):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.to(dtype=dtype)

    def _set_training_mode(self, train_mode):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.Linear)):
                m.train(train_mode)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

    def __repr__(self):
        return f'Net({self.features})'

def check_shape(shape):
    assert isinstance(shape, (list, tuple)), shape
    assert len(shape) == 3, shape
    assert shape[0] in {1, 3}, shape
    assert isinstance(shape[1], int) and isinstance(shape[2], int), shape
    assert shape[1] > 0 and shape[2] > 0, shape

def create_model(in_shape, out_shape, prm, device):
    check_shape(in_shape)
    model = Net(in_shape, out_shape, prm, device)
    return model, int(sum(p.numel() for p in model.parameters() if p.requires_grad))