import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.learning_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, num_classes)

        self._last_channels = self._last_channels
        self.total_params = sum(p.numel() for p in self.parameters())

    def build_features(self):
        layers = []
        # Example of using input channels (do not hardcode):
        layers.append(InvertedResidual(in_channels=self.in_channels, out_channels=32, stride=1, expand_ratio=4))
        # Add more layers to reach max_params within the limit.
        # Use prm['lr'], prm['momentum'] and self.device to configure training settings.
        # Use in_channels to derive the first conv's input channels (do NOT hardcode).
        self._last_channels = 32
        return nn.Sequential(*layers)

    def forward(self, x):
        # Example of using the first conv's input channels (do NOT hardcode):
        x = self.features[0](x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

    def _last_channels(self):
        if not self.features:
            return 0
        return self.features[-1].conv.out_channels

    def __repr__(self):
        return f"{self.__class__.__name__}(in_channels={self.in_channels}, out_channels={self._last_channels}, num_classes={self.num_classes})"


def check_shapes(prm, in_shape, device):
    model = Net(in_shape=in_shape, out_shape=(3,), prm=prm, device=device)
    return True

def train_func(model: torch.nn.Module, prm: dict, data: torch.utils.data.DataLoader) -> float:
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss()
    for inputs, labels in data:
        inputs, labels = inputs.to(prm['device']), labels.to(prm['device'])
        model.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.step()
    return model.get_last_metrics()

class TrainModule(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.to(prm['device'])
        self.criteria = (torch.nn.CrossEntropyLoss().to(prm['device']),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(prm['device'])
            labels = labels.to(prm['device'])
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()