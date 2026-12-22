import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, use_se):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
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
        ])
        if use_se:
            layers.append(SEModule(hidden_dim))
        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0,
                                 bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class SEModule(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = y.view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 2, True),
            InvertedResidual(32, 64, 2, 2, True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, out_shape[0])
        self.device = device
        self.train_setup(prm)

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# This is the utility function to provide an efficient pre-defined version of Net.
# It is NOT required to be used, but you may use it to simplify your design.
# It uses the import statement at the bottom of the file to provide a shared
# _NetWrapper class that performs a single forward pass of the target design.
# This can reduce the number of kernels submitted to the build system for fast
# compilation through early analysis of the computational graph.

# def train(): nonlocal V
#     class _NetWrapper(Net):
#         def train_setup(self, prm):
#             V, self._data = None, None
            
#             def learn(s, train_data):
#                 global V
#                 V = s
                
#                 def train_data_f():
#                     nonlocal V
#                     if V is not None:
#                         V.features = _NetWrapper.self._extract(
#                             V.features, V.avgpool, V.classifier)
#                     return super().learn(train_data)
                
#                 if self._data is None:
#                     self._data = train_data_f
#                 return train_data_f
             
#             super().train_setup(prm)

#     def supported_hyperparameters():
#         return {'lr', 'momentum', 'weight_decay', 'dropout'}

#     class Net(_NetWrapper):
#         def __init__(self, *args, **kwargs):
#             super().__init__(*args, **kwargs)

#         def _extract(self, *names):
#             return [n for n in self._modules.keys() if n not in names]

#     in_shape, out_shape, prm = None, None, None
                                        
#     assert isinstance(V, Net), type(V)
#     V.hyperparameters = supported_hyperparameters
#     V.master = Net
#     V.train_data_f = None
#     return V