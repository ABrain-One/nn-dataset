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

        if expand_ratio != 1:
            self.conv = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
            )
        else:
            self.conv = nn.Sequential()

        self.block = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(self.conv(x))
        else:
            return self.block(self.conv(x))

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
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

        # Depthwise separable convolutions
        for i in range(3):
            layers += [
                InvertedResidual(32, 32, 1, 1),
                InvertedResidual(32, 32, 2, 6),
            ]

        layers += [nn.AdaptiveAvgPool2d((1, 1))]
        self._last_channels = 32
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def __repr__(self):
        return f"{self.__class__.__name__}(in_channels={self.in_channels}, image_size={self.image_size}, num_classes={self.num_classes}, learning_rate={self.learning_rate}, momentum={self.momentum})"


def check_shape(prm):
    return prm['lr']

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model_config():
    return {'in_channels': 3, 'image_size': 32, 'num_classes': 10, 'learning_rate': 0.01, 'momentum': 0.9}

def test_model_config():
    model_config = get_model_config()
    return model_config['in_channels'], model_config['image_size'], model_config['num_classes'], model_config['learning_rate'], model_config['momentum']

def test_model_config():
    model_config = get_model_config()
    return model_config['in_channels'], model_config['image_size'], model_config['num_classes'], model_config['learning_rate'], model_config['momentum']

def test_check_shape():
    prm = {'lr': 0.01, 'momentum': 0.9}
    assert check_shape(prm) == 0.01

def test_get_hyperparameters():
    prm = get_hyperparameters()
    assert 'lr' in prm
    assert 'momentum' in prm

def test_get_model_config():
    model_config = get_model_config()
    assert 'in_channels' in model_config
    assert 'image_size' in model_config
    assert 'num_classes' in model_config
    assert 'learning_rate' in model_config
    assert 'momentum' in model_config

def test_InvertedResidual():
    inverted_residual = InvertedResidual(32, 32, 1, 1)
    assert inverted_residual(torch.randn(1, 32, 32, 32)).shape == torch.Size([1, 32, 32, 32])