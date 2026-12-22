import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, stride=1, dilation=1),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=3, padding=1, stride=1, dilation=1),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, kernel_size=3, padding=1, stride=1, dilation=1),
            Block(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, kernel_size=3, padding=1, stride=1, dilation=1),
            Block(512, 512)
        )
        self.classifier = nn.Linear(512 * 8 * 8, num_classes)

        self._set_training_props(prm)

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (8, 8))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def _set_training_props(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def train_setup(self, prm):
        self._set_training_props(prm)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f"{self.__class__.__name__}(params={sum(p.numel() for p in self.parameters() if p.requires_grad)})"

def check_shape(shape):
    assert isinstance(shape, tuple)
    assert len(shape) == 2
    assert isinstance(shape[0], int) and isinstance(shape[1], int)

def create_model(in_shape, out_shape, prm, device):
    check_shape(in_shape)
    model = Net(in_shape, out_shape, prm, device)
    assert isinstance(model, nn.Module)
    assert isinstance(model.features, nn.Sequential)
    assert isinstance(model.classifier, nn.Module)
    assert isinstance(model.criteria[0], nn.CrossEntropyLoss)
    assert isinstance(model.optimizer, torch.optim.SGD)
    assert isinstance(model, nn.Module)
    assert hasattr(model, 'train_setup') and callable(model.train_setup)
    assert hasattr(model, 'learn') and callable(model.learn)
    assert not hasattr(model, 'eval') and not hasattr(model, 'state_dict')
    assert not hasattr(model, 'cpu') and not hasattr(model, 'cuda')
    assert sum(p.numel() for p in model.parameters()) <= 500000
    return model