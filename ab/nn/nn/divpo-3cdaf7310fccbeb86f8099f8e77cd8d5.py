import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            # pointwise
            layers.append(
                nn.Conv2d(inp, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            # depthwise
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pointwise
            nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

        self._last_channels = 0

    def build_features(self):
        layers = []
        layers += [
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]

        # Expand and squeeze layers
        expand_ratio = 6
        out_channels = 32
        self._last_channels = out_channels
        layers += [
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=2, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=2, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
            InvertedResidual(32, 32, stride=1, expand_ratio=expand_ratio),
        ]
        self._last_channels = 32

        self._total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            self.optimizer.step()

    def __repr__(self):
        return self.__class__.__name__ + f'(in_channels={self.in_channels}, num_classes={self.num_classes}, lr={self.learning_rate}, momentum={self.momentum}, last_channels={self._last_channels}, params={self._total_params})'

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def _get_name_or_module(self, module):
        return module.state_dict().keys()

    def named_parameters(self, **kwargs):
        return super().named_parameters(**kwargs)

    def parameters(self, recurse=True):
        return super().parameters(recurse)

    def train(self, mode=True):
        return super().train(mode)

    def _get_name_or_module(self, module):
        return module.state_dict().keys()

    def named_parameters(self, **kwargs):
        return super().named_parameters(**kwargs)

    def parameters(self, recurse=True):
        return super().parameters(recurse)

    def train(self, mode=True):
        return super().train(mode)

    def _get_name_or_module(self, module):
        return module.state_dict().keys()

    def named_parameters(self, **kwargs):
        return super().named_parameters(**kwargs)

    def parameters(self, recurse=True):
        return super().parameters(recurse)

    def train(self, mode=True):
        return super().train(mode)

    def _get_name_or_module(self, module):
        return module.state_dict().keys()

    def named_parameters(self, **kwargs):
        return super().named_parameters(**kwargs)

    def parameters(self, recurse=True):
        return super().parameters(recurse)

    def train(self, mode=True):
        return super().train(mode)

    def _get_name_or_module(self, module):
        return module.state_dict().keys()

    def named_parameters(self, **kwargs):
        return super().named_parameters(**kwargs)

    def parameters(self, recurse=True):
        return super().parameters(recurse)

    def train(self, mode=True):
        return super().train(mode)

    def _get_name_or_module(self, module):
        return module.state_dict().keys()

    def named_parameters(self, **kwargs):
        return super().named_parameters(**kwargs)

    def parameters(self, recurse=True):
        return super().parameters(recurse)

    def train(self, mode=True):
        return super().train(mode)

    def _get_name_or_module(self, module):
        return module.state_dict().keys()

    def named_parameters(self, **kwargs):
        return super().named_parameters(**kwargs)