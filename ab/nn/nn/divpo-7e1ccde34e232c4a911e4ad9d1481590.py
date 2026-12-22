import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def train_setup(self, prm):
        self.to(prm.get('device', torch.device('cpu')))
        self.criteria = (nn.CrossEntropyLoss().to(prm.get('device', torch.device('cpu'))),)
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

    def __repr__(self):
        return f'InvertedResidual(inp={self.conv[0].in_channels}, oup={self.conv[3].out_channels}, stride={self.stride}, expand_ratio={self.conv[0].kernel_size[0] / self.conv[0].in_channels})'

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            InvertedResidual(32, 32, stride=2, expand_ratio=1),
            InvertedResidual(32, 64, stride=2, expand_ratio=6),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, out_shape[0])

        self._set_dtype_device(prm)

    def _set_dtype_device(self, prm):
        dtype, device = prm.get('dtype', torch.float32), prm.get('device', torch.device('cpu'))
        self.to(dtype=dtype, device=device)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self._set_dtype_device(prm)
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

    def __repr__(self):
        return f'Net(in_shape={self.features}, out_shape={self.classifier}, prm={self.device})'

    def __sizeof__(self):
        return sum(p.numel() for p in self.parameters())

    def get_memory_breakdown(self):
        total_params = 0
        total_macs = 0
        total_weight = 0
        for p in self.parameters():
            total_params += p.numel()
            total_weight += p.sum().item()
            total_macs += p.numel()
        total_weight_diff = total_weight - self.__sizeof__()
        total_weight_diff_ratio = total_weight_diff / total_weight
        return total_params, total_macs, total_weight, total_weight_diff, total_weight_diff_ratio

    def get_total_params(self):
        return sum(p.numel() for p in self.parameters())

    def get_total_macs(self):
        total_macs = 0
        for p in self.parameters():
            total_macs += p.numel()
        return total_macs

    def get_total_weight(self):
        return sum(p.numel() for p in self.parameters())

    def get_total_weight_diff(self):
        return self.get_total_weight() - self.__sizeof__()

    def get_total_weight_diff_ratio(self):
        return self.get_total_weight_diff() / self.get_total_weight()

    def get_total_weight_diff_ratio_after_pruning(self, pruning_ratio):
        return pruning_ratio