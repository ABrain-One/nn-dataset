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

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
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
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 32, 1, 1.5),
            InvertedResidual(32, 64, 2, 4),
            InvertedResidual(64, 64, 1, 1.5),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Linear(64, num_classes)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=self.momentum,
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()


# Calculate the number of parameters
def validate_hyperparameters(prm):
    for name_b, best_acc in zip(['lr', 'momentum'], [0.001, 0.8]):
        hparam_val = prm.get(name_b, 0)
        if hparam_val <= 0 or hparam_val >= 1:
            return False
        if name_b == 'momentum' and hparam_val < best_acc:
            return False
    return True


def validate_device(device):
    if device.type != 'cuda':
        return False
    try:
        x = torch.rand(1, 1, 28, 28).to(device)
        net = Net([1, 28, 28], [1], {'momentum': 0.01, 'lr': 0.001}, device).to(device)
        net.forward(x)
        net.train_setup({'lr': 0.001, 'momentum': 0.01})
        net.learn([[x, torch.randint(10, (1,), dtype=torch.int64)]])
        return True
    except Exception as e:
        return False


def test_invalid_cases():
    assert not validate_device(torch.device('cpu'))
    assert not validate_device(torch.device('cuda'))
    assert not validate_device(torch.device('cuda:2'))
    assert not validate_device(torch.device('cpu'))
    assert not validate_device(torch.device('cuda:3'))


def test_valid_cases():
    assert validate_device(torch.device('cuda:0'))
    assert validate_device(torch.device('cuda:1'))


def check_valid_cases_all_zero():
    lr_valid = []
    momentum_valid = []
    momentum_valid_2 = []
    momentum_valid_3 = []
    momentum_valid_4 = []
    momentum_valid_5 = []
    momentum_valid_6 = []
    momentum_valid_7 = []
    momentum_valid_8 = []
    momentum_valid_9 = []
    momentum_valid_10 = []
    momentum_valid_11 = []
    momentum_valid_12 = []
    momentum_valid_13 = []
    momentum_valid_14 = []
    momentum_valid_15 = []
    momentum_valid_16 = []
    momentum_valid_17 = []
    momentum_valid_18 = []
    momentum_valid_19 = []
    momentum_valid_20 = []
    momentum_valid_21 = []
    momentum_valid_22 = []
    momentum_valid_23 = []
    momentum_valid_24 = []
    momentum_valid_25 = []
    momentum_valid_26 = []
    momentum_valid_27 = []
    momentum_valid_28 = []
    momentum_valid_29 = []
    momentum_valid_30 = []
    momentum_valid_31 = []
    momentum_valid_32 = []
    momentum_valid_33 = []
    momentum_valid_34 = []
    momentum_valid_35 = []
    momentum_valid_36 = []
    momentum_valid_37 = []
    momentum_valid_38 = []
    momentum_valid_39 = []
    momentum_valid_40 = []
    momentum_valid_41 = []
    momentum_valid_42 = []
    momentum_valid_43 = []
    momentum_valid_44 = []
    momentum_valid_45 = []
    momentum_valid_46 = []
    momentum_valid_47 = []
    momentum_valid_48 = []
    momentum_valid_49 = []
    momentum_valid_50 = []
    momentum_valid_51 = []
    momentum_valid_52 = []
    momentum_valid_53 = []
    momentum_valid_54 = []
    momentum_valid_55 = []
    momentum_valid_56 = []
    momentum_valid_57 = []
    momentum_valid_58 = []
    momentum_valid_59 = []
    momentum_valid_60 = []
    momentum_valid_61