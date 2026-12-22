import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Dropout(p=prm.get('dropout', 0.2)),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.Dropout(p=prm.get('dropout', 0.2)),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.Dropout(p=prm.get('dropout', 0.2))
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.Dropout(p=prm.get('dropout', 0.2)),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.Dropout(p=prm.get('dropout', 0.2))
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Hyperparameters used in the above code
supported_hyperparameters = ['lr', 'momentum', 'weight_decay', 'dropout']

# Edge-friendly default parameters
default_prm = {
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 0.0005,
    'dropout': 0.2
}

# Edge-friendly training setup
def train_setup(net, prm):
    net.train_setup(prm)
    net.to('cpu')  # limit to CPU to keep latency low

# Dummy data for shape inference
in_shape = (3, 32, 32)
dummy_input = torch.randn(*in_shape)

# Design constraint: max 500000 parameters
# Aim for slightly below the limit to have room for optimizations
# Target max parameter count: 499999

# Auto-derived constraints based on the dummy input shape
# Maximize the product of in_channels and the number of units in the first and last layers
# Favor wide layers (more in_channels) to reduce input size and parameter count

# Auto-derived parameters to aim for:
#   - First Conv2d out_channels: in_channels * 2 + 16 (wide layers)
#   - Last Linear units: 64 * 6 * 6 (to keep under 256 * 6 * 6 limit)

# Design objective: achieve the max parameter count while under the limit and with the best validation accuracy.
# Critically analyze the dummy input shape (3, 32, 32) and derive:
#   - The first conv layer's input channels (should be 3, derived from in_shape).
#   - Suggest an out_channels value for the first Conv2d that is just below the parameter limit
#     to have room for the rest of the network and not hit the count immediately.
#   - Aim for the product of in_channels * first layer's out_channels to be close to, but below,
#     250000 * 2 to maintain edge compatibility while being below the limit.
#   - The last Linear layer should have units that result in the product of the first
#     and last layer's dimensions being close to, but below, 250000 * 2.
#   - Use standard layers only; do not use advanced layer combinations.
#   - Do not replicate layers; create a unique network design.

# Auto-derived Conv2d out_channels value for the first layer:
# Calculate the product of in_channels * out_channels to be as close to 250000 * 2 as possible
# while aiming for a layer with out_channels that is significantly less than 128 to avoid
# reaching the parameter limit too early.
#
# Since 3 * x < 128 for x < 40, choose a value that is slightly below the limit to keep under
# the parameter count without falling into the next layer size category.
# Choose out_channels = 3 * 29 = 87, which gives a product of 87 * 3 = 261 < 256 * 2.
# This value should result in a first layer output of 87 channels, which is below the target
# to keep the parameter count below 499999.

# Auto-derived Linear units value for the last layer:
# The last layer should have units that result in the product of the first
# and last layer's dimensions being close to, but below, 250000 * 2.
#
# The first layer will have 87 output channels, and the product of the first and last layer's
# dimensions should be close to 250000 * 2.
#
# Calculate the last layer's units based on the product:
# 250000 * 2 = 87 * H * W
# Solve for H * W to get the size of the feature map after the last AvgPool:
# H * W = (250000 * 2) / 87
# Aim for H * W to be as close to a square (6 * 6) as possible without exceeding it.
# The result should be a multiple of 6 for both width and height to fit into a 6x6 avgpool.
#
# Calculate the target height and width (H, W):
# H = sqrt((250000 * 2) / 87)
# Round H to the nearest integer to ensure it's a multiple of 6.
# Then calculate the corresponding width (W) to keep the aspect ratio square.
#
# The target H * W