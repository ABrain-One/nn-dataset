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
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  
        self.features = nn.Sequential(
            Block(self.in_channels, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, kernel_size=3, stride=1, padding=1),
            Block(256, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, kernel_size=3, stride=1, padding=1),
            Block(512, 512, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(512 * 8 * 8, out_shape[0])
        self.to(device); self.criteria = nn.CrossEntropyLoss().to(device)
        self._build_optimizer(prm)

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (8, 8))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def _build_optimizer(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def train_setup(self, prm):
        self.to(self.device); self.criteria = nn.CrossEntropyLoss().to(self.device)
        self._build_optimizer(prm)

    def learn(self, train_data):
        self.train();
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad();
            outputs = self.forward(inputs);
            loss = self.criteria(outputs, labels);
            loss.backward();
            nn.utils.clip_grad_norm_(self.parameters(), 3);
            self.optimizer.step()

    def __repr__(self):
        return "SimpleCNN-EdgeFriendly"

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) in (1, 3)
    assert isinstance(shape[0], int)
    if len(shape) == 3:
        assert shape[1] in (1, 3)

def load_model(in_shape, out_shape, prm, device):
    check_shape(in_shape); assert isinstance(prm, dict)
    all_classes = None
    model = Net(in_shape, out_shape, prm, device)
    if out_shape: all_classes = out_shape[0]
    return model, all_classes