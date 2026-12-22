import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(
                    in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(
                hidden_dim if expand_ratio != 1 else in_channels,
                hidden_dim,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_dim,
                bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(
                hidden_dim,
                out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False),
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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.blocks = nn.Sequential(
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 2, 2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self._in_ch = in_channels
        self._n_out = num_classes
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.3)
        self.weight_decay = prm.get('weight_decay', 1e-4)
        self.model_size_limit = 500000

    def build_classifer(self):
        def _make_layers(cfg):
            layers = []
            in_channels = 32
            for v in cfg:
                if v == 'M':
                    layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
                else:
                    layers += [
                        nn.Conv2d(in_channels, v, kernel_size=3, padding=1),
                        nn.BatchNorm2d(v),
                        nn.ReLU(inplace=True)
                    ]
                    in_channels = v
            return nn.Sequential(*layers)

        classifier_channels = [64, 128, 256, 512]
        classifier_config = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M']
        self.classifier = _make_layers(classifier_config)
        self.model_size = 0
        for v in self.classifier.modules():
            if isinstance(v, nn.Conv2d):
                self.model_size += v.weight.nelement()

    def get_value_from_tuple(self, t, idx, default=0):
        return (t[idx] if idx < len(t) else default)

    def make_layers(self, cfg, batch_norm=False):
        layers = []
        in_channels = self._in_ch
        for v in cfg:
            if v == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                v = int(v)
                layers += [
                    nn.Conv2d(in_channels, v, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True)
                ]
                if batch_norm:
                    layers += [nn.BatchNorm2d(v)]
                in_channels = v
        return nn.Sequential(*layers)

    def supported_hyperparameters(self):
        return {'lr', 'momentum', 'weight_decay', 'dropout'}

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 1e-4)
        )
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def forward(self, x):
        x = self.conv1(x)
        x = self.blocks(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def get_penalty(self, w, name='weight_decay'):
        if name == 'weight_decay':
            return self.weight_decay * sum((p.norm() ** 2).sum() for p in w)
        else:
            return 0

    def get_vgg11_depth(self):
        depth = 0
        for child in self.classifier.children():
            for module in child.children():
                if isinstance(module, nn.Conv2d):
                    depth += 1
        return depth

    def get_vgg11_params(self):
        cfg = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M']
        layers = []
        for v in cfg:
            if v == 'M':
                layers += ['M']
            else:
                layers += [nn.Conv2d(self._in_ch, v, kernel_size=3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                self._in_ch = v
        return layers

    def get_vgg11_reg(self):
        cfg = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M']
        layers = []
        for v in cfg:
            if v == 'M':
                layers += ['M']
            else:
                layers += [nn.Conv2d(self._in_ch, v, kernel_size=3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                self._in_