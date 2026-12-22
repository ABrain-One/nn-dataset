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
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 2, stride=1)
        self.layer2 = self._make_layer(32, 64, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [Block(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# This is the only part of the code that will be executed.
# It should generate a valid PyTorch model definition.

# Given input shape (C, H, W) and hyperparameters, output a valid model definition.
# The model should meet the following requirements:
# - Use only standard PyTorch layers and operations.
# - Have an overall parameter count <= 500000.
# - Be edge-friendly and operate within the given input shape constraints.
# - Use prm['lr'] and prm['momentum'] for the learning rate and momentum respectively.
# - If present, use prm['weight_decay'] for the weight_decay term in the optimizer.
# - If prm['dropout'] is set, the model should include a nn.Dropout layer after the classifier.
# - The model should be defined in the same format as the above template:
#   class Net(nn.Module): ...
# - No additional functions or class definitions outside Net.

# The generated model should be a valid CNN for image classification and should not exceed
# the parameter count limit. It should be designed to be edge-friendly and use the given
# input shape and hyperparameters.

# If prm['dropout'] is set, the model should include a nn.Dropout layer after the classifier.
# The Dropout rate should be set according to the following rules:
# - If 'dropout' is set and is less than 0.5, use a dropout rate of 0.5.
# - If 'dropout' is set and is greater or equal to 0.5, use a dropout rate of 0.7.

# The generated model should use the given 'in_shape' and 'out_shape' for input and output dimensions.
# The 'out_shape' parameter will always be provided and will always be a tuple of length 1 representing
# the number of classes. The 'in_shape' parameter will be provided according to the above-mentioned
# edge-friendly input shape constraints.

# The generated model should use the given 'prm' (parameters) dictionary for configuration.
# The 'prm' dictionary will always contain at least 'lr' and 'momentum' keys for the learning rate
# and momentum respectively. If 'weight_decay' is present in 'prm', the model should include it in
# the optimizer for regularization.

# The generated model should be the only definition to be emitted by the runner. No additional
# helper classes or functions should be defined outside of Net.

# The model should be designed to reach the fastest training time on the first epoch. Optimization
# is allowed, including standard library and third-party functions.

# The generated model should adhere to the following dimensions:
# Param count <= 500000
# Edge-friendly operation counts (FLOPs or equivalent):
#   Avg: < 500M
#   Any layer: < 1B
# Target layer counts:
#   Conv2d <= 64
#   Linear <= 16
#   MaxPool2d <= 16
#   BatchNorm2d <= 32

# The model should use the given 'in_shape' and 'out_shape' for input and output dimensions.
# The 'out_shape' parameter will always be provided and will always be a tuple of length 1 representing
# the number of classes. The 'in_shape' parameter will be provided according to the above-mentioned
# edge-friendly input shape constraints.

# The model should use the given 'prm' (parameters) dictionary for configuration.
# The 'prm' dictionary will always contain at least 'lr' and 'momentum' keys for the learning rate
# and momentum respectively. If 'weight_decay' is present in 'prm', the model should include it in
# the optimizer for regularization.

# The model should be designed to reach the fastest training time on the first epoch. Optimization
# is allowed, including standard library and third-party functions.

# The generated model should adhere