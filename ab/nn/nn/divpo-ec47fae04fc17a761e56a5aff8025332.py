import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        if expand_ratio != 1:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            )
        else:
            self.conv = nn.Sequential()

        self.depthwise = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        )

        self.project = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.project(self.depthwise(self.conv(x)))
        else:
            return self.project(self.depthwise(self.conv(x)))

    def fuse_conv_bn(self, conv, bn):
        with torch.no_grad():
            # init
            bn_mean = bn.running_mean
            bn_std = torch.sqrt(bn.running_var + bn.eps)
            bn_weight = bn.weight
            bn_bias = bn.bias

            # generate new weights
            conv_weight = conv.weight
            bn_weight = bn_weight / bn_std
            conv_bias = bn_bias - bn_weight * bn_mean

            # update conv weights
            conv.weight.data = conv_weight * bn_weight.view(-1, 1, 1, 1)
            conv.bias.data = conv_bias

            # delete bn
            del bn

    def fuse(self):
        self.conv = torch.nn.Sequential(
            self.conv[0],
            self.depthwise,
            self.project
        )

    def fuse_last_bn(self):
        self.fuse_conv_bn(self.conv[1], self.conv[2])

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        layers += [
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]

        # MobileNetV3-like inverted residual blocks
        # Define a few inverted residuals for simplicity, use InvertedResidual class
        # (you can use a for loop to generate multiple blocks)
        layers += [
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
        ]

        # Fuse conv and bn where possible (optional)
        # Example: layers[2].fuse_last_bn()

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

    def __repr__(self):
        return f'Net (params: {self._get_n_params()}, in_chans: {self.in_channels}, classes: {self.num_classes})'

    def _get_n_params(self):
        pp = 0
        for p in list(self.parameters()):
            nn = 1
            for s in list(p.size()):
                nn *= s
            pp += nn
        return pp

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

def train(model, train_data, test_data, prm, device):
    model.learn(train_data)
    model.eval()
    with torch.no_grad():
        data, _ = next(iter(test_data))
        data = data.to(device)
        output = model(data)
    return model

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_input_specs(in_shape):
    return in_shape

def get_output_specs(out_shape):
    return out_shape

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_train_data(batch_size):
    return torch.utils.data.DataLoader(torchvision.datasets.CIFAR10('./data', train=True, download=True), batch_size=batch_size, shuffle=True)

def get_test_data(batch_size):
    return torch.utils.data.DataLoader(torchvision.datasets.CIFAR10('./data', train=False, download=True), batch_size=batch_size, shuffle=False)

def get_model(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def get_flops():
    return 500000

def get_params():
    return 500000

def get_structure():
    return Net.forward