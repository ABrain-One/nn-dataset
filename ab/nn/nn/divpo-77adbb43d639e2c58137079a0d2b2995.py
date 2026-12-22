import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        self.num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Auto-generated size calculation:
# in_channels = 3 (for CIFAR-10 RGB)
# Pruned layer list: []
# The final layer design is subject to the size limit (500000 parameters).
# The above input/output channel counts and the layer list determine the architecture.
# Iterate to design the model, adhering to parameters <= 500000.
# Attempt to maximize the output feature map size after the first block.

# Constraints and guidelines:
# - Adhere to params <= 500000.
# - Use standard layers only; no batch norm eps, no sync batch norm, no group norm, no layer norm, no hard Swish.
# - Prefer depth to width: more layers than the reference design.
# - Target the output feature map size to be as close to 8x8 as possible after the first block.
# - For the first block, target the product of input and output channels to be as close to 32*32 as possible.
# - The first block should have a stride of 1 to avoid downsampling too early.
# - All blocks (except the last one) should have a stride of 1 to retain the 32x32 feature map size for the classifier.
# - The first block (after possible downsampling from the input) should have the minimum number of layers for the given input size to fit within the size constraint.

# Reference design for size guidance (may not be on the edge; provide as a target):
# Block_0 (your first choice among: BasicBlock, ResBlock, ResBlockSE; channels <= 32)
#   in_channels -> O -> out_channels (LReLU -> LReLU)
#   params <= 32 * 3 * (3 + 32 + 1) <= 3200
#   stride=1, downsample=None (to retain 32x32)
#   iter count: 2 (32 -> 32, 32 -> 32)
# Total params: 32 * 3 * 2 + 1 * 3 * 3 + 1 * 3 * 3 <= 500000
# Output feature map size: 32x32 -> 32x32

# Analyze the input shape and choose the best channel count for the first block.
# The target output feature map size should be as close to 8x8 as possible.
# Iterate to design the block and choose the best channel count that meets the size and parameter constraints.
# For each iteration:
# - If the product of input and output channels for the block is close to 32 * 32, prefer it to large channels.
# - If adding layers after the block would exceed the size constraint, prefer fewer layers.
# - Choose the largest channel count that does not exceed the parameter limit or results in an output feature map size below the target.

# Generate the model based on the above analysis with the given input shape and constraints.