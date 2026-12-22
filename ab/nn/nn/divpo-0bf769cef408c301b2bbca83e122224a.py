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
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True)
                )
            )

        layers.extend([
            nn.Sequential(
                nn.Conv2d(hidden_dim if expand_ratio != 1 else in_channels, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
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
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(in_channels=32, out_channels=16, stride=1, expand_ratio=2),
            InvertedResidual(in_channels=16, out_channels=24, stride=2, expand_ratio=3),
            InvertedResidual(in_channels=24, out_channels=32, stride=1, expand_ratio=4),
            InvertedResidual(in_channels=32, out_channels=64, stride=2, expand_ratio=5),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(64 * 6 * 6, out_shape[0])
        self.to_device(device)
        self.set_prm(prm)

    def train_setup(self, prm):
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

    def __forward__(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def forward(self, x):
        # JIT trace-- needs fixed-size dims
        if self.training:
            return self.__forward__(x)
        elif x.dim() == 5:  # NCHW -> 64x3x224x224xN -> 64x3x224x224x64
            B, C, H, W, N = x.size()
            x = x.view(-1, C, H, W)  # 64x3x224x224 -> 4096x3x224x224
            x = self.__forward__(x)  # 4096x3x224x224 -> 4096x64
            x = x.view(B, N, -1, x.size(-1))  # 4096x64 -> 64x64x64
            return x.mean(dim=2)  # -> 64x64
        else:
            return self.__forward__(x)

    def l1_param(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to_device(self, device):
        self.device = device
        self.cpu()  # force colllate_fn on same device as model

    def set_prm(self, prm):
        self.in_shape = (1, 3, 32, 32) if isinstance(prm, dict) else in_shape
        self.__bit__ = 8 if isinstance(prm, dict) else None
        self.hyperparameters = {'lr': 0.018554077129882992, 'momentum': 0.867239892334357}

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        if self.hyperparameters is not None:
            lr, momentum = self.hyperparameters['lr'], self.hyperparameters['momentum']
        else:
            lr, momentum = 0.018554077129882992, 0.867239892334357
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=0.01,
        )