import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(round(inp * expand_ratio))
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 4, 2)
        self.layer3 = self._make_layer(64, 128, 6, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

        self._last_channels = 128
        self.to(device)

    def _make_layer(self, inplanes, planes, blocks, stride):
        layers = []
        layers.append(InvertedResidual(inplanes, planes, stride, expand_ratio=1))
        for _ in range(1, blocks):
            layers.append(InvertedResidual(planes, planes, 1, expand_ratio=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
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


def check_shape(shape, train=True):
    batch = 1
    channels = 3
    height = 32
    width = 32
    if len(shape) == 4:
        assert shape[0] == batch
        assert shape[1] == channels
        assert shape[2] == height
        assert shape[3] == width
    elif len(shape) == 3:
        assert shape[0] == batch
        assert shape[1] == channels
        assert shape[2] == height * width
    elif len(shape) == 2:
        assert shape[0] == batch
        assert shape[1] == channels * height * width
    else:
        assert False, "Invalid shape length"


def check_device(model, device):
    assert model.to(device).device.type == device.type
    assert model.to(device).device.index == device.index


def test_model_small():
    device = torch.device("cpu")
    prm = {"lr": 0.001, "momentum": 0.9}
    in_shape = [3, 32, 32]
    out_shape = [10]
    model = Net(in_shape, out_shape, prm, device)
    check_shape(in_shape)
    check_device(model, device)


def test_model_large():
    device = torch.device("cpu")
    prm = {"lr": 0.001, "momentum": 0.9}
    in_shape = [3, 32, 32]
    out_shape = [10]
    model = Net(in_shape, out_shape, prm, device)
    check_shape(in_shape)
    check_device(model, device)


def test_train_setup():
    device = torch.device("cpu")
    prm = {"lr": 0.001, "momentum": 0.9}
    in_shape = [3, 32, 32]
    out_shape = [10]
    model = Net(in_shape, out_shape, prm, device)
    train_data = [
        (
            torch.rand(1, 3, 32, 32),
            torch.randint(0, 10, (1,), dtype=torch.long),
        ),
    ]
    model.train_setup(prm)
    model.learn(train_data)


def test_inverted_residual_small():
    device = torch.device("cpu")
    in_channels = 32
    out_channels = 32
    stride = 1
    expand_ratio = 1
    inverted_residual = InvertedResidual(in_channels, out_channels, stride, expand_ratio)
    check_shape([1, 32, 32])
    check_device(inverted_residual, device)


def test_inverted_residual_large():
    device = torch.device("cpu")
    in_channels = 32
    out_channels = 64
    stride = 2
    expand_ratio = 4
    inverted_residual = InvertedResidual(in_channels, out_channels, stride, expand_ratio)
    check_shape([1, 32, 32])
    check_device(inverted_residual, device)


def train(net, train_loader, optimizer, epoch):
    net.train()
    for input, target in train_loader:
        optimizer.zero_grad()
        output = net(input)
        loss = nn.CrossEntropyLoss()(output, target)
        loss.backward()
        optimizer.step()


def get_train_transforms(in_shape, prm):
    resize_size = 256
    crop_size = 224
    flip_prob = prm.get("flip_prob", 0.5)
    jitter_prob = prm.get("jitter_prob", 0.5)
    resize = torchvision.transforms.Resize