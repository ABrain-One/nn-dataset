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
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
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
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 128, 2, 2),
            InvertedResidual(128, 128, 1, 2),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        self.to(self.device)
        self._enable_calibration = True
        self.l1_norm = None
        self.l2_norm = None
        self.cross_entropy = nn.CrossEntropyLoss()
        self.momentum = 0.9
        self.learning_rate = 0.01

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)

    def learn(self, data_roll):
        self.train()
        for data, target in data_roll:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.forward(data)
            loss = self.criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_pipeline(train_data, prm, net, device):
    net.train_setup(prm)
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    l1, l2 = net.l1_norm, net.l2_norm
    l1, l2 = L1Loss(reduction='mean'), MSELoss(reduction='mean')
    cos_sim = nn.CosineSimilarity(dim=1, eps=1e-6)
    cos_sim_fn = lambda x: cos_sim(x.unsqueeze(1), x.unsqueeze(2))
    cos_sim_fn = torch.jit.script(cos_sim_fn)
    net.cos_sim = cos_sim_fn
    cos_sim_fn = torch.jit.script(cos_sim_fn)
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_sim_fn
    net.cos_sim = cos_