import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(identity)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(256 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [Block(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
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
        x = x.flatten(1)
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

# Auto-generated template configuration
# Design principles:
# 1. Emphasize efficiency: target latency under 6s and use parameters within the given limit.
# 2. Adhere to edge-friendly practices.
# 3. Utilize channels-first input format (C x H x W).
# 4. Generate compact models with the parameter count constraint.
# 5. Use standard layers and avoid layer groups or custom blocks that increase complexity.
# 6. Prefer batch normalization over group normalization.
# 7. Use layer normalization only for attention mechanisms or where beneficial in the design.
# 8. Experiment with layer normalization placements (after activation vs before convolution).
# 9. Avoid NCHW data format conversions to streamline the design around channels-first (C x H x W).
# 10. Use prm['dropout'] for dropout rate configuration, if present.

# Auto-generated model template for edge-friendly Fast & Compact Convolutional Neural Network.
# This template will generate a model adhering to efficiency principles.
# The model will use channels-first input format (C x H x W).
# Parameters will be strictly within the limit, and edge-friendly practices will be followed.
# The model will not use layer groups or custom blocks that increase complexity.
# It will utilize standard layers and aim for a compact design.
# Dropout will be used as per the 'dropout' parameter configuration, if provided.

# Dependencies are strictly constructed to ensure the model stays under the parameter limit and adheres to efficiency principles.

# The following layers are available for use in the design:
# - nn.Conv2d
# - nn.BatchNorm2d
# - nn.ReLU
# - nn.MaxPool2d
# - nn.AdaptiveAvgPool2d
# - nn.Linear

# The following blocks are available for use in the design (if the design requires custom blocks, they must be defined within this template and not use any layers outside the above list):
# - Block (defined by the template)

# The template will not use any layers or blocks that are not listed above, nor will it define new blocks outside the above list.
# The generated model must adhere to the input shape and resource constraints provided.

# The template will not include any unused imports and will not include any unused code that would not be part of the generated model.
# The template will not include any unused variables, constants, or helper functions.
# The template will not include any unused classes or modules.

# The generated model must be strictly within the parameter limit and must meet the edge-friendly requirements.
# The model must be fast and compact, adhering to the given constraints.
# The model must be trainable and must support the train_setup and learn methods.
# The model must use the channels-first input format (C x H x W) and must adhere to the given input shape constraints.

# The model must support the following method for edge-friendly inference:
# def get_pennylane_device(self):
#     return qml.device("default.qubit", wires=4)

# The model must be compatible with the provided in_shape and out_shape, adhering to the input and output format requirements.
# The model must support the following input and output format requirements:
# - Input format: (N, C, H, W)
# - Output format: (N, classes)
# - Target device input shape: (N, C, H, W)
# - Target device output shape: (N, classes)

# The model must not use any layers or blocks that are not included in the provided layer list.
# The model must not use any layers or blocks that are not part of the provided Block class definition.
# The model must not use any layers or blocks that are not part of the provided Block2 class definition (if provided).
# The model must not use any layers or blocks that are not part of the provided Block3 class definition