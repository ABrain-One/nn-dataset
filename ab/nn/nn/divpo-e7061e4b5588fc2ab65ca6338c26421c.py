import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 128, 2, 6),
        )
        self._block_size = 1
        self.layer1 = self._make_layer(InvertedResidual, 128, 128, 1, 6)
        self.layer2 = self._make_layer(InvertedResidual, 128, 256, 2, 6)
        self.layer3 = self._make_layer(InvertedResidual, 256, 512, 2, 6)
        self.layer4 = self._make_layer(InvertedResidual, 512, 512, 1, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, inplanes, planes, blocks, expand_ratio):
        layer = nn.ModuleList()
        layer.append(block(inplanes, planes, 1, expand_ratio))
        for _ in range(blocks - 1):
            layer.append(block(planes, planes, 1, expand_ratio))
        return nn.Sequential(*layer)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.fc(x)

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

# Auto-generated single-channel detector
class Detector:
    def build_training_model(self, prm):
        prm['shape'] = (1, 28, 28)
        prm['classes'] = 10
        prm['out'] = 'linear'
        return _V1(MultiOp(5, 40, False), TrainGraph(NnT(2, 0, 16), prm, 0), prm)

class _V1(nn.Module):
    def __init__(self, *m, r=0.2):
        super().__1init__()
        self.m = list(m)
        self.fc = nn.Linear(int(1920 * (1 - 0.2)), 32)
        self.n = nn.ModuleList([*self.m, nn.MaxPool2d(2, 2), self.fc])

    def forward(self, x): return nn.Sequential(*self.n)(x)

class TrainGraph(nn.Module):
    def __init__(self, *m, prm):
        super().__init__()
        _ = prm.get('bnn', 0)
        i = prm.get('int', 0)
        self.m = nn.ModuleList(list(m) + [nn.MaxPool2d(2, 2)] if i % 2 == 0 else [*m, nn.MaxPool2d(2, 2)])

    def forward(self, x): return nn.Sequential(*self.m)(x)

class MultiOp(nn.Module):
    def __init__(self, n, c, f=False):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 2, 1)
        self.f = f
        for _ in range(n):
            self.conv.weight.data = torch.rand_like(self.conv.weight)
        self.c = nn.Conv2d(c, 32, 1)

    def forward(self, x):
        y = self.conv(x)
        return self.c(y) * (x if self.f else 1)

class NnT(nn.Module):
    def __init__(self, n, m, s, e=0.5, i=0):
        super().__init__()
        self.m = min(m, n)
        self.e = e
        self.i = i

    def forward(self, x):
        _, c = x.shape
        v = int(self.i * self.e)
        w = c // self.m
        m = v < w
        a = torch.randn_like(x)
        return x * a if m else x * a[:, :, ::-1]

def supported_hyperparameters():
    return ['lr', 'momentum']

def v2():
    if 'trainer' not in globals():
        class Trainer:
            def __init__(self, model: torch.nn.Module, optim: torch.optim, device, prm):
                self.device = device
                self.model = model
                self.optimizer = optim
                self.loss_fn = torch.nn.CrossEntropyLoss().to(device)
                self.prm = prm
            def learn(self, train_data):
                if isinstance(train_data, torch.utils.data.IterableDataset):
                    train_data = iter(train_data)
                try:
                    data = next(train_data)
                    return self.step(data)
                except StopIteration:
                    return False
            def step(self, data):
                inputs