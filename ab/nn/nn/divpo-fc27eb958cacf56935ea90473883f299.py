import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
    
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __repr__(self):
        return f'Net({self.features}, {self.classifier})'

def check_shape_on_cuda(in_shape):
    net = Net(in_shape, out_shape=(100,), prm={'lr': 0.01, 'momentum': 0.9}, device='cuda')
    x = torch.rand(in_shape).to('cuda')
    y = net(x)
    assert y.shape[1] == 100
    return y.shape

def model(in_shape, out_shape):
    """
    Construct a complete neural network model.
    in_shape: (channel, height, width) tuple (e.g., (3, 224, 224))
    out_shape: (class_number, ) tuple expected by cross-entropy loss (e.g., (1000, ))
    Return an nn.Module representing the network, not trained.
    """
    in_channels = in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
    num_classes = out_shape[0]  # number of target classes

    class Intermediate(nn.Module):
        def __init__(self):
            super(Intermediate, self).__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                Block(32, 32),
                Block(32, 64, stride=2),
                Block(64, 64),
                Block(64, 128, stride=2),
                Block(128, 128),
                Block(128, 256, stride=2),
                Block(256, 256)
            )
            self._last_channel = 256

        def train_setup(self, prm):
            self.to('cuda')
            self.criteria = (nn.CrossEntropyLoss().to('cuda'),)
            self.optimizer = torch.optim.SGD(
                self.parameters(),
                lr=prm.get('lr', 0.01),
                momentum=prm.get('momentum', 0.9),
            )

        def learn(self, train_data):
            self.train()
            for inputs, labels in train_data:
                inputs = inputs.to('cuda')
                labels = labels.to('cuda')
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
                self.optimizer.step()

        def forward(self, x):
            x = self.features(x)
            return nn.functional.adaptive_avg_pool2d(x, (6, 6)).flatten(1)

    net = Intermediate()
    in_shape = (in_channels, 32, 32)  # fake-out input size, actual one will be determined by Intermediate
    check_shape_on_cuda(in_shape)  # ensure compatible with target shape
    return net.eval()