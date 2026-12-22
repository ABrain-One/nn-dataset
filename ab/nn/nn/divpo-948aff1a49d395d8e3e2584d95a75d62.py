import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = round(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, groups=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, groups=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 32, 1, 3),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 3),
            nn.MaxPool2d(2, 2),
            InvertedResidual(64, 128, 2, 6),
            InvertedResidual(128, 128, 1, 3),
            nn.MaxPool2d(2, 2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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
            self.optimizer.step()

# Here's an example of how to use the above hyper-parameters
# You can choose the most suitable ones for your model
# (you need to find the best ones empirically)
class SpecialNumber:
    def __init__(self, n):
        self.n = n
        self.prm = None
        self.cand = [0.01, 0.04, 0.08, 0.17, 0.30]

    def __next__(self):
        if self.cand:
            self.n = self.cand.pop(0)
        else:
            raise StopIteration
        return self.n

    def __iter__(self):
        return self

    def __call__(self, s):
        if s != 'lr':
            return None
        self.prm = SpecialNumber(0)
        return self

# Resource: this is how it's called from the parent class
# 2.1419310316603793e-08 <= 2.1419310316603793e-08 == 2.1419310316603793e-08 
# 35.887081189505534 * 2.1419310316603793e-08 == 0.0007458728405770026 
# 35.887081189505534 * 0.0007458728405770026 == 0.026643955760630685 
# 0.026643955760630685 * 35.887081189505534 <= 0.026643955760630685 * 35.887081189505534
class Fac:
    def __init__(self, n_t, n_s):
        self.n_t = n_t
        self.n_s = n_s
        self.cand = [0.01, 0.04, 0.08, 0.17, 0.30]
        self.val = []
        self.prm = SpecialNumber(0)

    def __iter__(self):
        return self

    def __next__(self):
        if self.cand:
            self.val.append(self.cand.pop(0))
            return self.val[-1]
        else:
            raise StopIteration

    def __call__(self, s):
        if s != 'lr':
            return None
        return self.prm(s)

    def __getattr__(self, attr):
        if attr == 'train_setup':
            return self.train_setup
        if attr == 'learn':
            return self.learn
        if attr == 'shape':
            return self.shape

    def train_setup(self, prm):
        prm = SpecialNumber(0)
        prm = prm.__next__
        prm = prm(True)
        prm = prm(False)
        prm = prm(False)
        prm = prm(False)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm = prm(True)
        prm