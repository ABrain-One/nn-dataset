import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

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
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 128, 2, 6),
            InvertedResidual(128, 128, 1, 6),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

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

# Auto-generated error-handling wrapper
try:
    import torch
    import torch.nn as nn
except ImportError as e:
    print(e, file=sys.stderr)
    print('Please ensure all dependencies are available. You may install them by running `pip install torch torchvision`. If you\'re running in Colab, try `!pip install torch torchvision`.', file=sys.stderr)
    sys.exit(1)



# Auto-generated payload
# Turn this script into a module by exporting the desired symbol
# E.g. `export Net` will export the Net class below
# See the docs for more details on how to design your model:
# https://docs.fast.ai/dev/developing_as_a_lib.html#Designing-Your-Module

# This is the expected interface for your module:
# class Net(nn.Module):
#     def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
#         super().__init__()
#         ...
#         self.learn = self.learn
#         self.train_setup = self.train_setup
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         ...
#     def train_setup(self, prm: dict) -> None:
#         ...
#     def learn(self, train_data: DataLoader) -> None:
#         ...

# The expected training loop is:
#   self.train_setup(prm)
#   for _ in range(epochs):
#       for x, y in train_data:
#           x, y = x.to(device), y.to(device)
#           self.learn((x, y))
#   return self

# The expected export interface is:
#   class Net(nn.Module):
#       def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
#           super().__init__()
#           self.learn = self.learn
#           self.train_setup = self.train_setup
#           ... build your model, then ...
#           self._blocks = nn.Sequential(*flatten_model(self))
#       def forward(self, x: torch.Tensor) -> torch.Tensor:
#           ...
#       def train_setup(self, prm: dict) -> None:
#           ...
#       def learn(self, train_data: DataLoader) -> None: ...
#   def supported_hyperparameters():
#       return {'lr', 'momentum'}
#   def flatten_model(model: nn.Module) -> List[nn.Module]:
#       ...
#   -> export Net

# You may import any Python Standard Library modules and no-ops:
# import math, os, random, math
# from typing import *
# from dataclasses import dataclass
# from functools import partial, reduce, lru_cache
# from collections import defaultdict, deque, namedtuple
# from itertools import islice, chain, product, repeat
# from operator import itemgetter, attrgetter, methodcaller
# from typing import Callable, Any, Optional
# from torch.nn.modules.utils import _pair
# from torch.nn import Module
# ModuleList = Union[Module, Iterable[Module]]
# from typing import Iterable
# from typing import overload

# Import must be at the start for AutoVCover to pick up
# You may use numpy and scipy if you want
# Import any libraries you need to support your model here
# For example, you may import torchvision.transforms.functional
# or import torch.nn.functional as F

# The above section is auto-generated and is used to enforce a specific interface
# for defining your model. You should NOT modify it.
# All of your imports should be placed into the import section above.
# You may add any additional helper classes or methods here.
# This is where you would define your InvertedResidual class.

# Define your InvertedResidual class here:

# This is the expected interface for your module:
# class Net(nn.Module):
#     def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
#         super().__init__()
#         ...
#         self.learn = self.learn
#         self.train_setup = self.train_setup
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         ...
#     def train_setup