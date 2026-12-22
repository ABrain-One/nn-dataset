import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.channel_expand_ratio = expand_ratio
        self.use_resampling = stride > 1

        out_channels_expand = in_channels * expand_ratio
        hidden_channels = int(out_channels_expand * 0.5)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels_expand, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels_expand),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels_expand, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_resampling:
            x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        return self.block(x)

    def supported_hyperparameters(self):
        return ['lr', 'momentum']

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.momentum = prm.get('momentum', 0.9)
        self.learning_rate = prm.get('lr', 0.01)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        layers += [
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]

        layers += [
            InvertedResidual(in_channels=32, out_channels=32, stride=2, expand_ratio=4),
            InvertedResidual(in_channels=32, out_channels=32, stride=1, expand_ratio=4),
            InvertedResidual(in_channels=32, out_channels=64, stride=2, expand_ratio=4),
            InvertedResidual(in_channels=64, out_channels=64, stride=1, expand_ratio=4),
        ]
        self._last_channels = 64
        self._total_params_limit = 500000
        self._build_until_here(layers)
        self._check_params_under_limit()
        return nn.Sequential(*layers)

    def _build_until_here(self, layers):
        last_valid_idx = 0
        for i, layer in enumerate(layers):
            self.add_module('layer_%d' % last_valid_idx, layer)
            last_valid_idx += 1

            param_count = self.get_param_count()
            if param_count > self._total_params_limit:
                break

    def _check_params_under_limit(self):
        param_count = self.get_param_count()
        if param_count > self._total_params_limit:
            to_remove = self.get_layers_after_last_valid(0)
            assert len(to_remove) > 0, 'No layers to remove'
            self._last_channels = to_remove[-1].in_channels
            self._build_until_here(to_remove)

    def get_layers_after_last_valid(self, last_valid_idx):
        layer_names = self._get_layer_names()
        last_layer_name = layer_names[last_valid_idx]
        last_layer = getattr(self, last_layer_name)
        next_layer_names = layer_names[last_valid_idx + 1:]
        next_layers = [getattr(self, name) for name in next_layer_names]

        new_channels = last_layer.out_channels
        new_depth = sum(layer.out_channels for layer in next_layers)
        new_params = new_channels * new_depth * 4

        if new_params <= self._total_params_limit:
            return []

        if last_valid_idx == 0:
            raise ValueError('Cannot find layers to remove.')

        return self.get_layers_after_last_valid(last_valid_idx - 1)

    def _get_layer_names(self):
        return [k for k in self.state_dict().keys() if k.startswith('layer_')]

    def get_param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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