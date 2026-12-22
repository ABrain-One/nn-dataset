import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 6),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU6(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)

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

# This is the automatically generated part where we create the net using the above helper for the first time.
# We must import the above module and call the method to actually create a net, because it is the first time
# we import the module here.

import torch.nn.functional as F
from torch.autograd import Variable
import math
import copy


def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(net, prm):
    # we do not use .to(device) here because the device is already set by .to(device) in Net.train_setup
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    net.optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum)
    net.criteria = (nn.CrossEntropyLoss(),)
    return net

def learn(net, train_data):
    # this is the core of the algorithm: it is imperative that it works with
    # PyTorch 1.7.0's DataLoader, torch.nn, and torch.optim with expected semantics
    # the API MUST be exactly as this comment shows.
    # Do NOT catch exceptions unless you're sure it's okay to do so.
    # Do NOT call net.train_setup(prm) here; it has already been called in this scope.
    device = net.device  # .to(device) has already been called on net
    net.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        net.optimizer.step()
def create_net(in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> torch.nn.Module:
    class_name = 'Net'
    module = types.ModuleType("module_" + class_name)
    module_code = swin_tiny_patch4_window7_224_lite_copy()  # <-- HERE
    exec(module_code, globals(), dict(spec=module, Net=Net))
    net = module.Net(in_shape, out_shape, prm, device)
    return net