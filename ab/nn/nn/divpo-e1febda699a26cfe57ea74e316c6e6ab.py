import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            self.optimizer.step()

# Auto-generated design criteria: params <= 500000, latency optimized.
in_channels = 3  # from dataset for edge-friendly channel-first (C x H x W) shape
in_shape = (3, 32, 32)  # edge-friendly channel-first shape (C x H x W)
out_shape = (10,)  # target class output shape
prm = {'lr': 0.01, 'momentum': 0.9}  # edge-friendly default hyperparams
device = torch.device('cpu')  # edge-friendly default device

# Analyze input shape to respect edge-friendly channel-first (C x H x W) constraint.
assert in_shape[0] == in_channels, "Input channels mismatch"

# Design constraints: apply only up to 3 unique layer types.
# Analyze the following base layers and choose NO MORE THAN 3 unique ones to use:
# Possible layer types: nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.Dropout, nn.Linear
# Choose NO MORE THAN 3 unique layer types to use in the design below.
# Candidate layer types (you may use any combination of these 3):
# nn.Conv2d, nn.BatchNorm2d, nn.ReLU (may appear up to 3 times)
# Selected layer type will be indicated with this comment: [Selected layer type]

# Auto-generated design guideline: favor small filters (<= 5) and use 1x1 convs for initial downsampling.
# Explain rationale: such patterns are more amenable to edge-friendly latency and parameter constraints.
# Expected layer pattern: [Selected layer type] --> Reduce-params-or-width --> [Selected layer type] --> Train --> Reduce-params-or-width

# Analyze parameter budget and latency budget to ensure they align with edge-friendly constraints.
# If prm['dropout'] is set, the design should NOT include BatchNorm2d layers to avoid edge-unfriendly behavior.
# If prm['dropout'] is NOT set, the design SHOULD include BatchNorm2d layers for edge-friendly training stability.

# Estimate the final parameter count by averaging across the layer types.
# The result will be used as the basis for the actual parameter count, clamped to the budget.
# The edge-friendly latency budget is tight, so the design should prioritize speed and parameter efficiency.

# Auto-generated design objective: achieve MAXIMUM accuracy within the parametric and latency constraints.
# Critique: the dataset does NOT support advanced patterns like residual connections, skip-connections, or SE blocks.
# The design MUST NOT rely on such patterns, and MUST NOT use pretrained blocks (only blocks defined in this scope).
# The goal is to achieve MAXIMUM accuracy with the given input shape, parameter budget, and latency budget.
# Analyze the input shape, choose NO MORE THAN 3 UNIQUE layer types from the candidate list, and design a fast and accurate network that:
# 1) Uses the in_shape (C x H x W) to derive the first conv's input channels.
# 2) Respects the parameter budget: params <= 500000
# 3) Meets the latency budget: edge-friendly (CPU-optimized)
# 4) Achieves the MAXIMUM accuracy on the training data, given the above constraints.

# Define the output shape and generate a unique name for this Net class to avoid naming collisions.
# The class name MUST be based on the first three words in the prompt, combined into a single CamelCase word:
# ["image", "classification", "CIFAR"] => ImageClassificationCIFARNet
# Use the following template to autogenerate the class name:
class_name = "".join([w.title() for w in ["image", "classification", "CIFAR"]]) + "Net"
# The resulting class name will be ImageClassificationCIFARNet.
# Now, implement the Net class below to match the input shape, meet the performance and accuracy goals,
# and use the autogenerated class name: ImageClassificationCIFARNet = Net(in_shape, out_shape, prm, device).

import torch.nn.functional as F

# [Selected layer type]: nn.Conv2d
# Reduce-params-or-width pattern: [Conv2d(in_channels, 16, 3, 1, 1), BatchNorm2d(16), ReLU(inplace=True)]
# This pattern reduces params by using a smaller kernel (3x3 -> 1x1) and fewer output channels.
# The design will NOT use SE blocks, skip-connections, or advanced patterns that may not fit within the edge-friendly parameter budget.
# The initial layer will downsample the input to a spatial size <= 16x16, and the design will NOT exceed the parameter budget.
# The layer will have the following constraints: stride <= 2, padding <= 1.
# The layer will NOT use output channels >= 64, and will NOT have an affine batch norm (no gamma parameter).
# The layer will use ReLU(inplace=True) and will NOT use leaky ReLU or any activation that may cause stability issues on edge devices.
# The layer will use padding "same" (padding=1) to maintain spatial size, and will NOT use padding > 1 to reduce the spatial size.
# The layer will use no more than 32 output channels to respect the parameter budget.
# The layer will use BatchNorm2d and will NOT use GroupNorm or any other normalization that may not be compatible with the edge-friendly training stability requirements.

# Example of a 1x1 ->