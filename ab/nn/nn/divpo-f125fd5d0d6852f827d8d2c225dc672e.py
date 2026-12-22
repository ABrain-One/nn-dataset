import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        if expand_ratio != 1:
            self.conv = nn.Sequential(
                # pw
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.conv = nn.Sequential(
                # dw
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = self.build_features(in_channels)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, num_classes)

        self._last_channels = self._last_channels or num_classes
        self.to_device(device)
        self.set_hyperparameters(prm)

    def build_features(self, in_channels):
        layers = []
        layers += [
            InvertedResidual(in_channels, 32, 2, 3),
            InvertedResidual(32, 32, 1, 3),
            InvertedResidual(32, 64, 2, 3),
            InvertedResidual(64, 64, 1, 3),
        ]
        self._last_channels = 64
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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

    def to_device(self, device):
        self.to(device)
        self.features.to(device)
        self.classifier.to(device)

    def set_hyperparameters(self, prm):
        self.lr = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def _last_channels(self):
        return self._last_channels

    def _max_channels(self):
        return 64

    def _total_channels(self):
        return self._last_channels + sum(c.out_channels for c in self.cells)

    def _total_depth(self):
        return sum(c.depth for c in self.cells)

    def _depth_factor(self):
        return 1.5

    def _depth_multiplier(self):
        return 1.5

    def _channel_multiplier(self):
        return 1.5

    def _block_counts(self):
        return {
            InvertedResidual: 10,
        }

    def _random_dropout(self):
        return 0.0

    def _random_hyperparameters(self):
        return {}

    def _hyperparameters(self):
        return {
            'lr': self.lr,
            'momentum': self.momentum,
        }

    def _build_blocks(self, in_channels, num_blocks):
        if not num_blocks:
            return []

        num_blocks = max(round(num_blocks * self._depth_multiplier()), 1)
        num_channels = max(round(in_channels * self._channel_multiplier()), 32)
        blocks = []
        for _ in range(num_blocks):
            block = InvertedResidual(in_channels, num_channels, 1, 3)
            blocks.append(block)
            in_channels = block.conv[-1].out_channels
        return blocks

    def _make_layers(self, in_channels, num_blocks):
        return nn.Sequential(*self._build_blocks(in_channels, num_blocks))

    def _build_cells(self):
        cell_class = InvertedResidual
        num_blocks = self._block_counts()[cell_class]
        num_channels = self._max_channels()

        cells = []
        for _ in range(num_blocks):
            in_channels = self._total_channels() // (2 ** (len(cells) + 1))
            cell = cell_class(in_channels, num_channels, 1, 3)
            cells.append(cell)

            if len(cells) > 1:
                cells[-2].out_channels = cell.in_channels
            if len(cells) > 2:
                cells[-3].out_channels = cells[-2].out_channels
        return cells

    def _build_backbone(self):
        cells = self._build_cells()
        layers = []
        for cell in cells:
            layers += cell.blocks
            layers[-1].out_channels = cell.out_channels

        self._last_channels = layers[-1].out_channels
        return nn.Sequential(*layers)

    def _build_model(self, in_shape, prm):
        self.device = torch.device('cpu')
        self.in_shape = in_shape
        self.out_shape = None
        self.cells = None
        self.hyperparameters = self._hyperparameters()
        self.backbone = self._build_backbone()
        self._last_channels = self.backbone._last_channels
        self.cells = self.backbone.cells
        self.out_channels = self.backbone.out_channels
        self.last_channels = self.backbone.last_channels

        self.out_channels = self.backbone.out_channels
        self.last_channels = self.backbone.last_channels
        self.last_stride = self.backbone.last