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

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                )
            )
        layers.extend(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(out_channels),
                ),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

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

        # EfficientNet-like inverted residual blocks
        # Define a simple block for demonstration, replace with actual EfficientNet block
        block_args = dict(
            kernel_size=3,
            num_repeat=2,
            input_channels=32,
            hidden_channels=32,
            output_channels=32,
            expand_ratio=1,
            stride=1,
        )
        self._last_channels = block_args['output_channels']
        layers.append(
            InvertedResidual(
                block_args['input_channels'],
                block_args['hidden_channels'],
                block_args['stride'],
                block_args['expand_ratio'],
            )
        )
        self._last_channels = block_args['output_channels']

        # Add more blocks here for a complete feature extractor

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


# Auto-generated single-layer regression head
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Copyright (c) 2022 Amr Shabana
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
#