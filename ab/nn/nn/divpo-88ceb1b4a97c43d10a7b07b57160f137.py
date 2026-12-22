import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels[0], self.num_classes)

    def build_features(self):
        layers = []
        layers += [
            nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        ]
        for _ in range(3):
            layers += self.expansion_block(64, 1, 1, 1, 64)
        for _ in range(3):
            layers += self.expansion_block(64, 1, 1, 1, 64)
        self._last_channels = [64]
        return nn.Sequential(*layers)

    def expansion_block(self, in_channels, stride, expand_ratio, conv_shortcut, out_channels):
        expand_channels = int(in_channels * expand_ratio)
        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(in_channels, expand_channels, kernel_size=1, padding=0, bias=False),
                nn.BatchNorm2d(expand_channels),
                nn.ReLU(inplace=True),
            ]
        layers += [
            nn.Conv2d(expand_channels, expand_channels, kernel_size=3, stride=stride, padding=1, groups=expand_channels, bias=False),
            nn.BatchNorm2d(expand_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(expand_channels, out_channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if conv_shortcut:
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        return layers

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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

class DietNet:
    def __build_diet_branch__(self, **_):
        raise NotImplemented

    def make_divisible(x, div=8):
        return max(int(x / div) * div, div)

    def __learn_target__(self, y, *_, _y_last=None):
        y = y.view(-1, 1) if _y_last is None else y
        return y.squeeze(-1) if _y_last is None else _y_last

    def __init__(self, cfg, prm, data):
        if prm:
            _tmp = {k.replace('!', '').replace('.', '_'): v for k, v in prm.items()}
            _tmp.setdefault('h_dim', int(5e3 / cfg.bs))
            _tmp.setdefault('lr', 3e-3 / cfg.bs)
            prm = _tmp
        self.use_aux = False
        self.device = cfg.device
        self._dtype = torch.float32 if prm.get('dtype', None) is None else torch.float64
        self._dtype_d = self._dtype if prm.get('dtype_d', None) is None else torch.float64
        self.num_classes = cfg.num_classes
        if 'r_d' not in prm:
            prm['r_d'] = 0.32
        prm.setdefault('h_dim', 64)
        self._d_div = int(1e4 / cfg.bs)
        self._d_div_d = self._d_div
        self._d_div_p = 3 if cfg.shape == (3, 1, 1) else 2
        _div = self.make_divisible
        _div_p = int(prm.get('div_p', _div(1000, self._d_div_p)))
        _div_d = int(prm.get('div_d', _div(1000, self._d_div_d)))
        _div_c = int(prm.get('div_c', _div(1000, self._d_div)))
        _div_e = int(prm.get('div_e', _div(1000, self._d_div)))
        _div_e_d = int(prm.get('div_e_d', _div(1000, self._d_div_d)))
        _div_e_p = int(prm.get('div_e_p', _div(1000, self._d_div_p)))
        _div_e_d_p = int(prm.get('div_e_d_p', _div(1000, self._d_div_p)))
        _div_e_c_p = int(prm.get('div_e_c_p', _div(1000, self._d_div_p)))
        _div_e_d_c_p = int(prm.get('div_e_d_c_p', _div(1000, self._d_div_p)))
        _div_b = int(prm.get('div_b', _div(1000, self._d_div)))
        self.in_feat_dim = cfg.in_feat_dim
        _div_c_d = int(prm.get('div_c_d', _div(1000, self._d_div_d)))
        _div_b_d = int(prm.get('div_b_d', _div(1000, self._d_div_d)))
        _div_c_d_p = int(prm.get('div_c_d_p', _div(1000, self._d_div_p)))
        _div_b_d_p = int(prm.get('div_b_d_p', _div(1000, self._d_div_p)))
        _div_b_p = int(prm.get('div_b_p', _div(1000, self._d_div_p)))
        _div_b_c_p = int(prm.get('div_b_c_p', _div(1000, self._d_div_p)))
        _div_b_d_c_p = int(prm.get('div_b_d_c_p', _div(1000, self._d_div_p)))
        _div_b_p_d_c_p = int(prm.get('div_b_p_d_c_p', _div(1000, self._d_div_p)))
        _div_b_d_