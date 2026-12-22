import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        self.num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            Block(256, 512, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        self.criteria = nn.CrossEntropyLoss().to(device)
        self._build_optimizer(prm)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def _build_optimizer(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )
    def ensure_compatible(self, prm):
        if 'weight_decay' not in prm:
            prm['weight_decay'] = 0.0005
        return prm

def check_shape(o):
    assert isinstance(o, (tuple, list)) and len(o) == 3, 'out_shape must be a list or tuple of length 3'
    assert all(isinstance(i, int) and i > 0 for i in o), 'out_shape values must be positive integers'

def validate_prm(prm):
    assert isinstance(prm, dict), 'prm must be a dict'
    assert 'lr' in prm and isinstance(prm['lr'], (int, float)), 'prm must have a numeric lr'
    assert 'momentum' in prm and isinstance(prm['momentum'], (int, float)), 'prm must have a numeric momentum'

def supported_hyperparameters():
    return {'lr', 'momentum'}

def generate_model(in_shape, out_shape, prm, device):
    check_shape(out_shape)
    validate_prm(prm)
    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super(Net, self).__init__()
            self.device = device
            self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
            self.num_classes = out_shape[0]  # number of target classes
            self.features = nn.Sequential(
                Block(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
                Block(32, 64, stride=2),
                Block(64, 128, stride=2),
                Block(128, 256, stride=2),
                Block(256, 512, stride=2),
                nn.AdaptiveAvgPool2d((6, 6)),
                nn.Flatten(),
            )
            self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
            self.criteria = nn.CrossEntropyLoss().to(device)
            self._build_optimizer(prm)

        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x

        def train_setup(self, prm):
            self.to(self.device)
            self.criteria = nn.CrossEntropyLoss().to(self.device)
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
                loss = self.criteria(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
                self.optimizer.step()

        def _build_optimizer(self, prm):
            self.optimizer = torch.optim.SGD(
                self.parameters(),
                lr=prm.get('lr', 0.01),
                momentum=prm.get('momentum', 0.9),
                weight_decay=prm.get('weight_decay', 0.0005)
            )
        def ensure_compatible(self, prm):
            if 'weight_decay' not in prm:
                prm['weight_decay'] = 0.0005
            return prm
    model = Net(in_shape, out_shape, prm, device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert param_count <= 500000, f"Total parameter count must be less than or equal to 500000, but it is {param_count}"
    return model