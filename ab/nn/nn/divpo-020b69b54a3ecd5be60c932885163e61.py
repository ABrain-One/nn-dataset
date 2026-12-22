import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])

        layers.extend([
            nn.Conv2d(hidden_dim if expand_ratio != 1 else in_channels,
                      hidden_dim // (expand_ratio if expand_ratio > 1 else 1),
                      kernel_size=3, stride=stride, padding=1, groups=hidden_dim // (expand_ratio if expand_ratio > 1 else 1),
                      bias=False),
            nn.BatchNorm2d(hidden_dim // (expand_ratio if expand_ratio > 1 else 1)),
            nn.ReLU6(inplace=True)
        ])

        if stride == 1 and expand_ratio == 1:
            layers.extend([
                nn.Conv2d(hidden_dim // (expand_ratio if expand_ratio > 1 else 1), out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            ])
        else:
            layers.append(nn.Conv2d(hidden_dim // (expand_ratio if expand_ratio > 1 else 1), out_channels, kernel_size=1, stride=1, padding=0, bias=False))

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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input, do not hardcode
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 128, 1, 6),
            InvertedResidual(128, 128, 1, 6),
            InvertedResidual(128, 128, 1, 6),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Dropout(p=0.2),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU6(inplace=True)
        )
        self.classifier = nn.Linear(512, num_classes)
        self._init_weights()
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# This is the base case for the final model design.
# If you need to:
#
#   a. Reproduce the current behavior (avoid changes).
#      - The most frequent change is the addition of "v2" after the module name
#        (e.g., replace "Layer" with "Layer2").
#        This is the most common case, but you should also be able to handle
#        the following cases with no changes:
#          - Remove any modifications to the current case (e.g., "Layer" -> "")
#          - Add "2" to the end of the current case (e.g., "Layer" -> "Layer2")
#   b. Perform the minimum number of changes.
#   c. Ensure that all modules exist, and that you do not use any additional
#      namespaces (e.g., net.old_name["layer"] instead of net.new_name)
#   d. The resulting name must be an unmodified property of the super class
#      (such as self.classname or self._classname).
#   e. Examples of correct and incorrect cases:
#      - 20_GELU_v2 -> 20_GELU2
#      - 04_GELU_v2 -> 04_GELU2
#      - 20_GELU_v1 -> 20_GELU
#      - 20_GELU_v0 -> 20_GELU2 (added "2" to the end)
#      - 04_GELU_v1 -> 04_GELU (removed new "2" from the end)
#      - 04_GELU_v0 -> 04_GELU_v0 (new name not possible)
#
# To be clear: you should never have "20_GELU_v2" and "04_GELU_v1" at the same
# time. For more details, check the official specs:
# https://docs.fast.ai/layers.activations#GELU.
#
# This check does not require you to find all valid names.
#
# The only requirements are:
#
# - Do not create a new namespace (e.g., use v2_layer instead of v2_layer2).
# - Do not change existing valid names (e.g., v1_layer_v0 -> v1_layer).
#
# The current case is: Layer_v1 (current) => Layer_v2 (desired).
# The base is: copy.copy(Layer_v1)
# The new valid name is: <INT>_Layer_v2
# If you can't find a valid number, <INT> is None.
#
# Note that you should only apply these changes if you cannot modify the base
# class (i.e., Layer_v1.__name__).
#
# Example: 
#  - Layer_v1.x_name = lambda x: copy.copy(Layer_v1).cache_name(x, <INT>)
#  - Layer_v1.cache_name = lambda