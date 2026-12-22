import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.functional.relu(self.block(x) + self.skip(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(2, 2)
        )
        self.layer1 = self.make_layer(128, 128, 2, stride=1)
        self.dropout1 = nn.Dropout(0.2)
        self.layer2 = self.make_layer(128, 256, 2, stride=2)
        self.dropout2 = nn.Dropout(0.3)
        self.layer3 = self.make_layer(256, 512, 2, stride=2)
        self.dropout3 = nn.Dropout(0.4)
        self.fc = nn.Linear(512, num_classes)

        self._init_weights_xavier(self.stem)
        self._init_weights_xavier(self.layer1)
        self._init_weights_xavier(self.layer2)
        self._init_weights_xavier(self.layer3)
        self._init_weights_xavier(self.fc)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [Block(in_channels, out_channels, stride=stride)]
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _init_weights_xavier(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm1d):
            m.weight.data.fill_(1)
            if m.bias.data is not None:
                m.bias.data.zero_()

    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.dropout1(out)
        out = self.layer2(out)
        out = self.dropout2(out)
        out = self.layer3(out)
        out = self.dropout3(out)
        out = F.avg_pool2d(out, out.size()[2])
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

    def train_setup(self, prm):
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

# utility for the case when the dataset is small and cannot be fully loaded into memory
class MixDataset(torch.utils.data.Dataset):
    def __init__(self, datasets, weights=None, transform=None):
        self.datasets = datasets
        self.transform = transform
        if weights is None:
            weights = [1.0] * len(datasets)
        else:
            assert len(weights) == len(datasets)
        self.weights = weights
        self.indices = list(range(len(datasets)))
        random.shuffle(self.indices)

    def __getitem__(self, index):
        dataset_index = self.indices[index % len(self.indices)]
        return self.datasets[dataset_index][index % len(self.datasets[dataset_index])]

    def __len__(self):
        return sum(len(dataset) for dataset in self.datasets)

def train_dataset_small(dataset, batch_size, shuffle=True):
    # when the dataset is small and cannot be fully loaded into memory
    datasets = [dataset[i:i + 10000] for i in range(0, len(dataset), 10000)]
    if shuffle:
        random.shuffle(datasets)
    return torch.utils.data.DataLoader(MixDataset(datasets, weights=[0.1, 0.9]),
                                       batch_size=batch_size,
                                       shuffle=False,
                                       num_workers=1,
                                       drop_last=True)

def train_dataset_small_1(dataset, batch_size):
    return train_dataset_small(dataset, batch_size, shuffle=True)

def train_dataset_small_2(dataset, batch_size):
    return train_dataset_small(dataset, batch_size, shuffle=False)

class ExternalDataset:
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x, y = self.ds[idx]
        return x, y

    def unbind(self):
        return self

    def __add__(self, other):
        return ExternalDataset(self.ds + other.ds)

    def shuffle(self):
        return self

    def repeat(self, times):
        return self

    def batch(self, batch_size):
        return train_dataset_small_1(self, batch_size)

    def batch_another(self, batch_size):
        return train_dataset_small_2(self, batch_size)

import random
import math
import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
import types
import os
import types
from collections import OrderedDict


def _get_model(x, _constants_1, _constants_2):
    _constants_3 = _constants_1[0]
    _constants_4 = _constants_1[1]
    _constants_5 = _constants_1[2]
    _constants_6 = _constants_1[3]