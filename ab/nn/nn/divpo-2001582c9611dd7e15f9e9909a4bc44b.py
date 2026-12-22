import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # this is 3 for RGB images
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128)
        )
        self.block1 = self._make_block(128, 256, 2, 1)
        self.block2 = self._make_block(256, 512, 2, 1)
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_block(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

bounds = 500000  # Total number of parameters cannot exceed this.

# Compute the model using the given input shape (in compliance with the constraint).
# Since the constraint is to derive the first conv's input channels from the input shape,
# we need to ensure the resultant model's total parameters do not exceed bounds.
# Design the model so that it meets this criterion.
# If the input shape is (batch, channels, height, width), derive the first conv's input channels as in_channels = in_shape[1].
# Then compute the model with the given parameters and get the total number of parameters as the sum of
# torch.nn.utils.parameters_to_vector(layer.parameters()).nelement() for each layer in the model.

# For example, if in_shape=(10, 3, 32, 32), then in_channels=3.
# The resulting model must have a total parameter count that does not exceed the given bounds.

# Since this is the design specification for the model, you must analyze the proposed
# structure below and generate a valid implementation using the given input shape.
# Validate that the total parameter count of the model does not exceed bounds.
# Return only the class definition of the model.

# For example, if the base structure might be as follows:
# ---------------------------------------
# |     Net(                      |
# |         (stem: Sequential{    |
# |             Conv2d(3, 32, 3)  |
# |             ReLU)             |
# |             ...                |
# |         }                     |
# |         (block1: Sequential{  |
# |             Block(32, 32)     |
# |             ...                |
# |         }                     |
# |         ...                   |
# |     )                        |
# ---------------------------------------
# You should generate the complete class definition such as:
# ---------------------------------------
# def class Block(nn.Module):
#     def __init__(self, in_channels, out_channels, stride):
#         ... (complete with implementation) ...
#     def forward(self, x):
#         ...
#     ...
# ---------------------------------------
# Then:
# def class Net(nn.Module):
#     def __init__(self, in_shape, out_shape, prm, device):
#         ... that implements the feature
#         ... extractor below ...
#         self.stem = ...
#         self.block1 = ...
#         ... with the correct input
#         ... channels and such
#         ... that respects the
#         ... parameter limit. ...
#     def forward(self, x):
#         ...
#     ...
# ---------------------------------------

'''SUPPORTED CONFIGURATIONS: in_channels->3, kernel_size->3, padding->1,
                           pooling->'MaxPool2d', activation->'ReLU',
                           BatchNorm->'BatchNorm2d' '''

'''TARGET PARAMETER COUNT: between 300K and 350K.
                       Note: this is an average count
                       derived from channel and
                       matrix multiply operations,
                       excluding BatchNorm and
                       activation bias parameters.'''

'''TRANSFORMS MAY USE: adjust_brightness, adjust_contrast,
                     adjust_sharpness, autocontrast,
                     equalize, solarize, solarize_add,
                     ColorJitter (any combination of:
                     brightness, contrast, and/or
                     either hue or saturation at up to
                     0.9 each), RandomGrayscale (p=0.2),
                     RandomOrder (probability to place
                     any given augmentations in any
                     order), and any combination of the
                     aforementioned.'''

'''CIFAR-10 CLASSES: 'airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck'.'''

'''GRADUATE-ADAPTED STRUCTURE (may contain rounding errors and/or
additional steps not listed below):
Block(in_channels, out_channels, stride=1) -->
relu -->
maxpool2d(kernel_size=2, stride=2)

 Repeat By (stride, count):
 (1, 1), (2, 1), (2, 1), (2, 1), (1, 1), (2, 1), (2, 1), (2, 1), (1, 1), (1, 2)
 -->
 AdaptiveAvgPool2d(6)

 Final classifier is Linear(in_features=512x6x6, out_features=10) '''

import math

# Since we are supposed to derive the first conv's input channels from the input shape,
# we need to find a configuration that fits within the parameter budget and matches the
# given target parameter count.

# The