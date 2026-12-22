import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.stride = stride
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 2, expand_ratio=3),
            Block(32, 32, 1, expand_ratio=3),
            Block(32, 64, 2, expand_ratio=3),
            Block(64, 64, 1, expand_ratio=3),
        )
        self.layer1 = self._make_layer(Block, 64, 64, 3, 1, expand_ratio=3)
        self.layer2 = self._make_layer(Block, 64, 128, 2, 1, expand_ratio=3)
        self.layer3 = self._make_layer(Block, 128, 128, 1, 1, expand_ratio=3)
        self.layer4 = self._make_layer(Block, 128, 256, 2, 1, expand_ratio=3)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def _make_layer(self, block, in_channels, out_channels, blocks, stride, expand_ratio):
        layers = []
        layers.append(block(in_channels, out_channels, stride, expand_ratio))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, 1, expand_ratio))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

# Edge-friendly latency budget implies a more compact model.
# The following block size and expansion ratio should be tuned to meet the latency constraint.
# The provided block and parameter values are illustrative and may need tuning to meet the latency constraint.
block_config = {
    'mobilenet': {'depth_multiplier': 1.0, 'width_multiplier': 1.0},
    'efficientnet': {'width_coefficient': 1.0, 'depth_coefficient': 1.0, 'resolution_multiplier': 1.0},
    'ghostnet': {'width_multiplier': 1.0, 'ghost_expansion': 1.0, 'ghost_block_count': 3},
    'ghostv2': {'width_multiplier': 1.0, 'ghost_expansion': 1.0, 'ghost_block_count': 3},
    'resnet': {'block_size': 3, 'width_factor': 1.0},
    'vgg': {'block_size': 2, 'width_factor': 1.0},
    'densenet': {'block_config': (6, 12, 24, 16), 'width_factor': 1.0},
    'efficientvit': {'transformer_expansion': 1.0, 'transformer_layers': 9},
}

class MobileNetBlock(Block):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__(in_channels, out_channels, stride, expand_ratio)
        self.expand_ratio = expand_ratio

    def conv_setting(self, inp, oup, stride):
        return int(inp * self.expand_ratio), oup, stride

    def build_expand_layer(self, layer_index, inp, oup, stride):
        hidden_dim, out_channels, s = self.conv_setting(inp, oup, stride)
        return nn.Sequential(
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, s, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def build_no_expand_layer(self, layer_index, inp, oup, stride):
        return nn.Sequential(
            nn.Conv2d(inp, oup, 3, stride, 1, groups=inp, bias=False),
            nn.BatchNorm2d(oup),
            nn.ReLU6(inplace=True),
            nn.Conv2d(oup, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def build_layer(self, layer_index, inp, oup, stride):
        if layer_index == 0:
            self.conv = self.build_no_expand_layer(layer_index, inp, oup, stride)
        else:
            self.conv = self.build_expand_layer(layer_index, inp, oup, stride)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}