import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, stride=1)
        self.block1 = Block(64, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(64, 128, kernel_size=3, padding=1, stride=1)
        self.block3 = Block(128, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block4 = Block(128, 256, kernel_size=3, padding=1, stride=1)
        self.block5 = Block(256, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block6 = Block(256, 512, kernel_size=3, padding=1, stride=1)
        self.block7 = Block(512, 512)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.classifier = nn.Linear(512, num_classes)

        self.to(device)
        self._set_optimizer(prm)

    def _set_optimizer(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def forward(self, x):
        x = self.conv1(x)
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool2(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.pool3(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.pool4(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self._set_optimizer(prm)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self._get_name()) + ')'

    def _get_name(self):
        if hasattr(self, '_last_name'):
            return self._last_name
        else:
            return self.__class__.__name__

    def _set_name(self, name):
        self._last_name = name

    def _get_full_name(self):
        module_names = []
        parent = self.parent
        while parent is not None:
            module_names.append(parent._last_name)
            parent = getattr(parent, '_last_parent', None)
        module_names.reverse()
        layers_str = ' '.join(module_names)
        return self._get_name() + ('' if not layers_str else ' (' + layers_str + ')')

    def _get_single_name(self, name, suffix):
        if not suffix:
            return name
        else:
            return name + suffix

    def _create_from(self, module_class, module_name, in_channels, out_channels, kernel_size, padding, stride, bias=False):
        module_name = self._get_single_name(module_name, '')
        module = module_class(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, bias=bias)
        module._set_name(module_name)
        module._set_parent(self)
        self._modules[module_name] = module
        return module

    def _create_conv(self, module_name, in_channels, out_channels, kernel_size, padding, stride, bias=False):
        return self._create_from(nn.Conv2d, module_name, in_channels, out_channels, kernel_size, padding, stride, bias)

    def _create_bn(self, module_name, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        return self._create_from(nn.BatchNorm2d, module_name, num_features, num_features, 1, 0, 1, affine=affine)

    def _create_linear(self, module_name, in_features, out_features, bias=False):
        return self._create_from(nn.Linear, module_name, in_features, out_features, 1, 0, 1, bias)

    def _create_pool(self, module_name, kernel_size, stride, padding):
        return self._create_from(nn.MaxPool2d, module_name, None, None, kernel_size, padding, stride)

    def _create_block(self, block_class, module_name, in_channels, out_channels, kernel_size, padding, stride):
        module_name = self._get_single_name(module_name, '_block')
        block = self._create_from(block_class, module_name, in_channels, out_channels, kernel_size, padding, stride)
        return block

    def _set_parent(self, parent):
        self._last_parent = parent
        self._last_name = self.__class__.__name__

    def _get_parent(self):
        return getattr(self, '_last_parent', None)

    def _add_module(self, parent, name, module):
        if parent is None:
            self.add_module(name, module)
        else:
            parent.add_module(name, module)
        return module

    def _make_layers(self, in_channels, out_channels, kernel_size, padding, stride, repeat_times):
        layers = []
        for i in range(repeat_times):
            layers.append(self._create_block(Block, 'block%d' % (i + 1), in_channels, out_channels, kernel_size, padding, stride))
            in_channels = out_channels
        return nn.Sequential(*layers)