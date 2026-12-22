import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels * expansion, kernel_size=kernel_size, padding=padding, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels * expansion)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, stride=1)
        self.layer1 = Block(32, 32, kernel_size=3, padding=1, stride=1)
        self.layer2 = Block(32, 64, kernel_size=3, padding=1, stride=2)
        self.layer3 = Block(64, 128, kernel_size=3, padding=1, stride=2)
        self.layer4 = Block(128, 256, kernel_size=3, padding=1, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        in_channels = 256 * 6 * 6
        num_classes = int(out_shape[0])
        self.classifier = nn.Linear(in_channels, num_classes)
        self._build(in_shape, prm)

    def _build(self, in_shape, prm):
        self._modules['stem'] = nn.Sequential(
            self.stem,
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self._modules['features'] = nn.Sequential(
            self.layer1,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer2,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer3,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer4
        )
        self._modules['classifier'] = nn.Sequential(
            self.avgpool,
            nn.Flatten(),
            self.classifier
        )

    def forward(self, x):
        x = self.stem(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
    
    def __add__(self, other):
        return sum(self.values()) + sum(other.values())

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4, shape
    assert shape[1] in {1, 3}, shape[1]

def get_model(in_shape, out_shape, prm, device):
    check_shape(in_shape)
    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super().__init__()
            self.device = device
            self.features = nn.Sequential(
                nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, stride=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                Block(32, 32, kernel_size=3, padding=1, stride=1),
                nn.MaxPool2d(kernel_size=2, stride=2),
                Block(32, 64, kernel_size=3, padding=1, stride=1),
                nn.MaxPool2d(kernel_size=2, stride=2),
                Block(64, 128, kernel_size=3, padding=1, stride=1),
                nn.MaxPool2d(kernel_size=2, stride=2),
                Block(128, 256, kernel_size=3, padding=1, stride=1),
                nn.AdaptiveAvgPool2d((6, 6)),
            )
            self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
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
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 3)
                self.optimizer.step()

    __globals__ = globals()
    for __name__, __obj__ in globals().items():
        if isinstance(__obj__, type) and issubclass(__obj__, nn.Module):
            if __name__ != 'Net':
                __globals__[__name__] = __obj__
    _Net = Net(in_shape, out_shape, prm, device)
    param_count = sum(p.numel() for p in _Net.parameters() if p.requires_grad)
    assert param_count <= 500000, param_count
    return _Net