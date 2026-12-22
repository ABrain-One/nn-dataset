import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # should be 3 for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes)
        )

        self.to(device)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.dropout(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate a dummy in_shape that adheres to (C, H, W) channels-first convention for CIFAR-10 (3 channels, 32x32)
dummy_in_shape = (3, 32, 32)
out_shape = (10,)  # 10 class labels for CIFAR-10
prm = {'lr': 0.01, 'momentum': 0.9}  # Example hyperparameter combination, should include 'lr' and 'momentum'

# Pick an edge-friendly size to ensure it meets latency constraints
edge_friendly_size = 32  # Example value, must be one of [16, 24, 32] to meet latency requirements

# Calculate the effective receptive field size based on the edge-friendly size
# The effective receptive field size is the size of the smallest feature map in the first block
# We use a simple calculation here that assumes a 5x5 convolution with padding=2
effective_rf_size = edge_friendly_size + 2 * (5 - 1)  # 5x5 conv with padding=2

# Design the model with the computed effective receptive field size
# The first conv layer's input channels should match the effective receptive field size
# We must ensure that the input channels do not exceed 3 (for CIFAR-10)
# The product of the first conv's out_channels and the effective rf size must not exceed 500000 params
# The kernel size must be odd to maintain the effective receptive field size
# We can calculate the maximum number of output channels based on the number of output channels in the first block
# We will use a simple block with 32 out_channels as a starting point
max_out_channels = (500000 // effective_rf_size) * 3  # Maximum out_channels for the first conv

# Define the block with a fixed number of out_channels (32)
class SimpleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=2):
        super(SimpleBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

# Calculate the number of output feature maps after the first block
# We use a simple calculation here to ensure the effective receptive field size remains the same
# The effective rf size is preserved by maintaining the stride and padding such that the output size is equal to the input size
# The kernel size and stride are chosen such that the effective rf size is preserved after the first block
# This ensures that the effective receptive field size does not exceed the edge-friendly size
# We then calculate the number of output channels such that the total parameters do not exceed 500000
# The input channels must not exceed 3 for CIFAR-10
input_channels_max = 3
out_channels_max = max_out_channels

# Calculate the kernel size based on the effective receptive field size and the maximum out_channels
# We must ensure that the kernel size is odd to maintain the effective receptive field size
# We also ensure that the number of output channels does not exceed the maximum allowed
# The kernel size is derived from the effective receptive field size and the maximum out_channels
# The stride is derived from the effective receptive field size to ensure the output size is the same as the input size
# The padding is derived from the kernel size to maintain the effective receptive field size
# We iterate over possible kernel sizes to find the one that meets all the constraints
kernel_size = None
for possible_kernel_size in [3, 5, 7]:  # Possible kernel sizes for the first conv
    # Calculate the effective receptive field size after the first block
    # We use the effective rf size as the input height/width for the stride calculation
    # The stride is derived from the effective rf size to ensure the output size is the same as the input size
    effective_rf_after_block = effective_rf_size
    stride = (effective_rf_after_block + 2 * (possible_kernel_size - 1) - effective_rf_after_block) // (effective_rf_after_block - 1) + 1
    
    # Calculate the number of output channels for the first conv
    # We use the effective rf size to calculate the number of output feature maps
    # The number of output channels is then derived from the total number of output feature maps and the maximum allowed
    out_channels = min(out_channels_max, int((effective_rf_size ** 2) * out_channels_max / (effective_rf_size ** 2)))
    
    # Calculate the input channels for the first conv
    # We use the effective rf size to calculate the number of input feature maps
    # The input channels must not exceed the maximum allowed
    in_channels = min(input_channels_max, int((effective_rf_size ** 2) * input_channels_max / (effective_rf_size ** 2)))
    
    # Calculate the padding based on the kernel size and stride
    # We use the effective rf