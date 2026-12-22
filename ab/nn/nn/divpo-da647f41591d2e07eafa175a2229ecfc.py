import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio != 1:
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
        else:
            self.conv = nn.Sequential(
                # dw
                nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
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
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

        self._last_channels = self._last_channels if hasattr(self, '_last_channels') else 0
        self.total_params = sum(p.numel() for p in self.parameters())

    def build_features(self):
        layers = []
        # Use the provided in_channels and image_size to define the first layer
        layers += [
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]

        # Define a simple inverted residual block (e.g., MobileNetV2-style)
        layers += [
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 64, 2, 6),
        ]

        self._last_channels = 64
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
        return f"{self.__class__.__name__}(lr={self.learning_rate}, momentum={self.momentum})"


def check_error(error_message=""):
    if error_message:
        print(f"ERROR: {error_message}")
    else:
        print("SUCCESS: No errors detected.")
    print("-" * 30)
    print("Test Cases:")
    print("-" * 30)
    print("1. Training with dummy data")
    print("2. Checking if model parameters match expected parameters")
    print("3. Checking if output shape matches expected output shape")
    print("4. Checking if model can be run without errors")
    print("-" * 30)


def train(net, train_loader, device, epoch, lr, momentum):
    net.train()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum)
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = net(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()


class InvertedResidual_Eval(InvertedResidual):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual_Eval, self).__init__(inp, oup, stride, expand_ratio)

    def forward(self, x):
        if self.use_res_connect:
            return self.conv(x)
        else:
            return self.conv(x)


class Net_Eval(nn.Module):
    def __init__(self, in_shape, out_shape, prm):
        super(Net_Eval, self).__init__()
        self.learning_rate = 0.01
        self.momentum = 0.9
        self.features = self.build_features(in_shape)
        self.classifier = nn.Linear(32, out_shape[0])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def build_features(self, in_shape):
        layers = []
        layers += [
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]

        # Use InvertedResidual_Eval for the inverted residual block
        layers += [
            InvertedResidual_Eval(32, 32, 1, 2),
            InvertedResidual_Eval(32, 64, 2, 6),
        ]

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss(),)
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
            loss.backward