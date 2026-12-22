import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = in_channels * expand_ratio
        self.conv = nn.Sequential(
            # Depthwise
            nn.Conv2d(in_channels, hidden_dim, 3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, stride=1, padding=0, bias=False),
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

        # MobileNetV2-style inverted residual blocks
        for i in range(3):
            layers += [
                InvertedResidual(32, 32, 1, 2),
                InvertedResidual(32, 32, 1, 2),
            ]

        self._last_channels = 32
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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

    def __repr__(self):
        return f"{self.__class__.__name__}(in_channels={self.in_channels}, image_size={self.image_size}, num_classes={self.num_classes}, learning_rate={self.learning_rate}, momentum={self.momentum})"


def check_shape(shape):
    assert len(shape) == 4
    assert shape[0] == 3
    assert shape[1] == 32
    assert shape[2] == 32
    assert shape[3] == 32

def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'

class ModelBuilder:
    def __init__(self, in_shape, out_shape, prm):
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.device = get_device()
        check_shape(in_shape)

    def train_setup(self, prm):
        self.model = Net(self.in_shape, self.out_shape, prm, self.device)
        self.model.train_setup(prm)

    def learn(self, train_data):
        self.model.learn(train_data)

    def build_model(self):
        self.train_setup(self.prm)
        return self.model

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def create_model(in_shape, out_shape, prm):
    mb = ModelBuilder(in_shape, out_shape, prm)
    return mb.build_model()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def net_id():
    return '_____'

def train_collate_fn(data):
    return data

class Trainer:
    def __init__(self, device, net, prm):
        self.device = device
        self.net = net.to(device)
        self.prm = prm
        self.optimizer = torch.optim.SGD(
            self.net.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def train_setup(self, prm):
        self.net.train_setup(prm)

    def learn(self, train_data):
        self.net.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.net(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            self.optimizer.step()

    def train_epoch(self, train_data):
        self.learn(train_data)

    def eval_setup(self):
        self.net.eval()
        self.optimizer = torch.optim.SGD(
            self.net.parameters(),
            lr=self.prm.get('lr', 0.01),
            momentum=self.prm.get('momentum', 0.9),
        )

    def eval_step(self, batch):
        inputs, labels = batch
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        with torch.no_grad():
            outputs = self.net(inputs)
            return outputs, labels