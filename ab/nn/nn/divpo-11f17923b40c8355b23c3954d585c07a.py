import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            Block(32, 64, kernel_size=3, stride=1, padding=1, groups=32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, kernel_size=3, stride=1, padding=1, groups=64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, kernel_size=3, stride=1, padding=1, groups=128),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __next_block_config__(self, in_channels, out_channels, stride):
        groups = 1
        if stride > 1:
            groups = out_channels
        return in_channels, out_channels, stride, 1, groups

    def __get_kwargs__(self, block_cfg, in_channels, out_channels, stride=1):
        in_channels, out_channels, stride, padding, groups = self.__next_block_config__(in_channels, out_channels, stride)
        kwargs = {
            'in_channels': in_channels,
            'out_channels': out_channels,
            'kernel_size': 3,
            'stride': stride,
            'padding': padding,
            'groups': groups
        }
        return kwargs

    def __make_layers__(self, cfg, in_channels, layer_idx):
        layer_list = []
        for out_channels in cfg:
            if out_channels == 'M':
                layer_list += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layer_list += [Block(**self.__get_kwargs__(layer_idx, in_channels, out_channels))]
                in_channels = out_channels
            layer_idx += 1
        return nn.Sequential(*layer_list)

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.stem = None
        self.layer1 = None
        self.layer2 = None
        self.layer3 = None
        self.layer4 = None
        self.classifier = None

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.stem = None
        self.layer1 = None
        self.layer2 = None
        self.layer3 = None
        self.layer4 = None
        self.classifier = None

    def __del__(self):
        self.__exit__()

    def __del__(self):
        self.__exit__()

    def __del__(self):
        self.__exit__()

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __next_block_config__(self, in_channels, out_channels, stride):
        groups = 1
        if stride > 1:
            groups = out_channels
        return in_channels, out_channels, stride, 1, groups

    def __get_kwargs__(self, block_cfg, in_channels, out_channels, stride=1):
        in_channels, out_channels, stride, padding, groups = self.__next_block_config__(in_channels, out_channels, stride)
        kwargs = {
            'in_channels': in_channels,
            'out_channels': out_channels,
            'kernel_size': 3,
            'stride': stride,
            'padding': padding,
            'groups': groups
        }
        return kwargs

    def __make_layers__(self, cfg, in_channels, layer_idx):
        layer_list = []
        for out_channels in cfg:
            if out_channels == 'M':
                layer_list += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layer_list += [Block(**self.__get_kwargs__(layer_idx, in_channels, out_channels))]
                in_channels = out_channels
            layer_idx += 1
        return nn.Sequential(*layer_list)

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.stem = None
        self.layer1 = None
        self.layer2 = None
        self.layer3 = None
        self.layer4 = None
        self.classifier = None

    def __del__(self):
        self.__exit__()