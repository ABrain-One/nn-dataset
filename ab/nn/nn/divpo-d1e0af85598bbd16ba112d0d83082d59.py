import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1)
        self.layer1 = nn.Sequential(Block(32, 32), Block(32, 32, stride=2))
        self.layer2 = nn.Sequential(Block(32, 64), Block(64, 64, stride=2))
        self.layer3 = nn.Sequential(Block(64, 128), Block(128, 128, stride=2))
        self.layer4 = nn.Sequential(Block(128, 256), Block(256, 256, stride=2))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "Tiny EfficientNet-like model"

def check_shape(shape):
    assert isinstance(shape, (list, tuple)), "shape must be list or tuple, but got {}".format(type(shape))
    assert len(shape) == 4, "shape must be of form (B, C, H, W), but got shape: {}".format(shape)

def validate_shape(in_shape, channel_first):
    if channel_first:
        assert in_shape[1] in [1, 3], "Channel must be 1 or 3, but got: {}".format(in_shape[1])
    else:
        assert in_shape[0] in [1, 3], "Channel must be 1 or 3, but got: {}".format(in_shape[0])

def get_channels(in_shape, channel_first):
    if channel_first:
        return in_shape[1]
    else:
        return in_shape[0]

def get_class():
    class TinyEfficientNet(object):
        def __init__(self):
            self.model = None

        def fit(self, in_shape, out_shape, prm):
            check_shape(in_shape)
            validate_shape(in_shape, channel_first=True)
            in_channels = get_channels(in_shape, channel_first=True)

            self.model = Net(
                in_shape=in_shape,
                out_shape=out_shape,
                prm=prm,
                device=torch.device('cpu')
            )

            self.__model_size = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        def set_id(self, uid):
            self.__id = uid

        def predict(self, X):
            return self.model(X).argmax(1)

        def __repr__(self):
            return "TinyEfficientNet:{}".format(self.__id)

        def __str__(self):
            return self.__repr__()

        def get_model_size(self):
            return self.__model_size

        def get_id(self):
            return self.__id

    return TinyEfficientNet

# Auto-generated error message to simulate a runtime error
class RuntimeError(Exception):
    """
    Exception raised for errors in the input.
    """
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)

def _import_or_install():
    try:
        import efficientnet_pytorch  # noqa: F401
    except ImportError:
        try:
            from pip._internal.operations import install
            install.main(['efficientnet-pytorch'])
        except ImportError:
            try:
                from pip._internal.cli import cmdoptions
                from pip._internal.commands import install
                from pip._internal.req import parse_requirements
                from pip._internal.utils.misc import get_installed_distributions
                from pip._internal.utils.misc import get_prog
                from pip._internal.utils.misc import get_project_name
                from pip._internal.utils.misc import get_url_requires_version
                install_command = install.InstallCommand(
                    cmdoptions.make_option_parser(),
                    name=get_prog(),
                    version=get_project_name(),
                    args=parse_requirements(
                        get_url_requires_version(get_installed_distributions())
                    ),
                )
                install_command.run()
            except Exception as e:
                raise RuntimeError("Failed to install 'efficientnet-pytorch' package") from e

def get_model():
    _import_or_install()
    from efficientnet_pytorch import EfficientNet

    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super(Net, self).__init__()
            self.device = device
            self.efficientnet = EfficientNet.from_name('efficientnet-b0')
            self.efficientnet._conv_head[0] = nn.Conv2d(
                in_channels=in_shape[1],
                out_channels=self.efficientnet._conv_head[0].in_channels,
                kernel_size=self.efficientnet._conv_head[0].kernel_size,
                stride=self.efficientnet._conv_head[0].stride,
                padding=self.efficientnet._conv_head[0].padding,
                bias=self.efficientnet._conv_head[0].bias
            )
            self.classifier = nn.Linear(self.efficientnet._fc.in_features, out_shape[0])

        def forward(self, x):
            x = self.efficientnet.extract_features(x)