import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size, padding):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])

        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, padding, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])

        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False))
        self.conv = nn.Sequential(*layers)

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def forward_fuse(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )

        self.block1 = InvertedResidual(32, 16, stride=1, expand_ratio=3, kernel_size=3, padding=1)
        self.block2 = InvertedResidual(16, 24, stride=2, expand_ratio=3, kernel_size=3, padding=1)
        self.block3 = InvertedResidual(24, 32, stride=2, expand_ratio=4, kernel_size=3, padding=1)
        self.block4 = InvertedResidual(32, 64, stride=2, expand_ratio=4, kernel_size=3, padding=1)

        self._drop_path = None
        self._drop_path_prob = prm.get('drop_path', 0.0)
        self._drop_path_layers = ['block1', 'block2', 'block3', 'block4']
        self._build_drop_path_layers()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flat = nn.Flatten()
        self.head = nn.Linear(64, num_classes)

    def _build_drop_path_layers(self):
        if self._drop_path_prob == 0.0: return

        if self._drop_path is None:
            self._drop_path = torch.nn.ModuleDict()

        for name in self._drop_path_layers:
            drop_prob = self._drop_path_prob
            drop_layers = [
                nn.Dropout2d(drop_prob),
                nn.Identity()
            ]
            setattr(self, f'{name}.drop', nn.Sequential(*drop_layers))

    def _get_drop_path_layer(self, name):
        return getattr(self, f'{name}.drop') if self._drop_path_prob > 0.0 else nn.Identity()

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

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

    def __next_size(self, block_size):
        return block_size * 2 if block_size * 2 <= 256 else block_size

    def __next_channels(self, base_channels, block_size):
        return base_channels * block_size if base_channels * block_size <= 32 else base_channels

    def __round_channels(self, channels):
        return round(channels / 8) * 8

    def __round_size(self, size):
        return round(size)

    def __round_num_blocks(self, num_blocks):
        return round(num_blocks)

    def __round_exp_kernel_size(self, exp_kernel_size):
        return round(exp_kernel_size / 8) * 8

    def __round_stride(self, stride):
        return round(stride)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self._get_drop_path_layer('block1')(x)
        x = self.block2(x)
        x = self._get_drop_path_layer('block2')(x)
        x = self.block3(x)
        x = self._get_drop_path_layer('block3')(x)
        x = self.block4(x)
        x = self._get_drop_path_layer('block4')(x)
        x = self.pool(x)
        x = self.flat(x)
        return self.head(x)

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def train_setup(self, prm):
        self.to('cuda')
        self.criteria = (nn.CrossEntropyLoss().to('cuda'),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to('cuda')
            labels = labels.to('cuda')
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def __repr__(self):
        return f"{self.__class__.__name__}(drop_path_prob={self._drop_path_prob})"