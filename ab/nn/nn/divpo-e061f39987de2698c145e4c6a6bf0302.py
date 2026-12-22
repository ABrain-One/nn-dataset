import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # Example block: (expand 32 -> 32, depthwise 32 -> 32, project 32 -> 32)
            # Replace with actual blocks based on architecture below
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(32),
            # Add more blocks as needed

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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

# Architecture template with block and size calculation

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self._expand_conv = None
        self._depthwise_conv = None
        self._project_conv = None

        hidden_channels = in_channels * expand_ratio
        self._expand_conv = (
            nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU6(inplace=True),
            )
            if expand_ratio != 1
            else None
        )

        self._depthwise_conv = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
        )

        self._project_conv = (
            nn.Sequential(
                nn.Conv2d(hidden_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if expand_ratio != 1
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x):
        if self._expand_conv is not None:
            x = self._expand_conv(x)
        x = self._depthwise_conv(x)
        if self._project_conv is not None:
            x = self._project_conv(x)
        if self.use_res_connect:
            x = x + x
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_block_params(prm):
    # Example block parameters, replace with actual values
    return {
        'in_channels': 32,
        'out_channels': 32,
        'stride': 1,
        'expand_ratio': 4
    }

def get_fix_size():
    # Example fix_size calculation
    return 32

def get_act_layer(act_layer_name):
    # Example activation layer
    if act_layer_name == 'ReLU':
        return nn.ReLU
    elif act_layer_name == 'LeakyReLU':
        return nn.LeakyReLU
    elif act_layer_name == 'SELU':
        return nn.SELU
    else:
        raise ValueError(f"Unsupported activation layer: {act_layer_name}")

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        block_params = get_block_params(prm)
        fix_size = get_fix_size()
        act_layer = get_act_layer(prm.get('act_layer', 'ReLU'))

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            act_layer(inplace=True)
        )
        self.layers = nn.Sequential(
            InvertedResidual(**block_params),
            nn.BatchNorm2d(block_params['out_channels']),
            act_layer(inplace=True),
            nn.Conv2d(block_params['out_channels'], 32, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(32),
            # Add more blocks as needed

            nn.AdaptiveAvgPool2d((fix_size, fix_size)),
            nn.Flatten(),
            nn.Linear(32 * fix_size * fix_size, 512),
            act_layer(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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