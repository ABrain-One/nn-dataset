import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def profile(self, x):
        return self.conv(x).sum().item()

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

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

        # MobileNetV3 inspired inverted residual blocks
        # Define a single inverted residual block for simplicity
        layers += [
            InvertedResidual(32, 32, 1, 2),
        ]

        self._last_channels = 32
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

    def get_hyperparameters(self):
        return {'lr': self.learning_rate, 'momentum': self.momentum}

    def get_memory_breakpoint(self, budget):
        with torch.no_grad():
            x = torch.zeros((1, self.in_channels, self.image_size, self.image_size), device=self.device)
            return self.profile(x) > budget

    def profile(self, x):
        return sum(p.numel() for p in self.parameters())

    def is_memory_efficient(self):
        return self.get_memory_breakpoint(500000)

    def get_efficient_channels(self, budget):
        if not self.is_memory_efficient:
            return 0

        def _recursive_channel_reduction(m, budget):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                if m._last_channels.numel() * m.kernel_size[0] * m.kernel_size[1] * m.out_channels > budget:
                    m._last_channels = torch.nn.Parameter(torch.empty(int(budget / (m.kernel_size[0] * m.kernel_size[1]))))

        self.apply(_recursive_channel_reduction)
        return sum(p.numel() for p in self.parameters())

    def get_last_channels(self):
        def _recursive_last_channels(m):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                return m._last_channels

        return list(self.modules())[-2]

    def is_efficient_channels(self):
        return self.get_last_channels().numel() > 0

    def reduce_channels(self):
        if not self.is_efficient_channels():
            return

        def _recursive_channel_reduction(m):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                m._last_channels.data.zero_()

        self.apply(_recursive_channel_reduction)
        self._last_channels = self.get_last_channels()
        self._last_channels.data.zero_()

    def get_last_channels(self):
        def _recursive_last_channels(m):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                return m._last_channels

        return list(self.modules())[-2]

    def is_efficient_channels(self):
        return self.get_last_channels().numel() > 0

    def reduce_channels(self):
        if not self.is_efficient_channels():
            return

        def _recursive_channel_reduction(m):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                m._last_channels.data.zero_()

        self.apply(_recursive_channel_reduction)
        self._last_channels = self.get_last_channels()
        self._last_channels.data.zero_()

    def get_last_channels(self):
        def _recursive_last_channels(m):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                return m._last_channels

        return list(self.modules())[-2]

    def is_efficient_channels(self):
        return self.get_last_channels().numel() > 0

    def reduce_channels(self):
        if not self.is_efficient_channels():
            return

        def _recursive_channel_reduction(m):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                m._last_channels.data.zero_()

        self.apply(_recursive_channel_reduction)
        self._last_channels = self.get_last_channels()
        self._last_channels.data.zero_()

    def get_last_channels(self):
        def _recursive_last_channels(m):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                return m._last_channels

        return list(self.modules())[-2]

    def is_efficient_channels(self):
        return self.get_last_channels().numel() > 0

    def reduce_channels(self):
        if not self.is_efficient_channels():
            return

        def _recursive_channel_reduction(m):
            if isinstance(m, (nn.Conv2d, InvertedResidual)):
                m._last_channels.data.zero_()

        self.apply(_recursive_channel_reduction)
        self._last_channels = self.get_last_channels()