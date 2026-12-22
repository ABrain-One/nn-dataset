import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        hidden_dim = in_channels * expand_ratio
        self.conv = nn.Sequential(
            # Depthwise
            nn.Conv2d(in_channels, hidden_dim, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 64, 2, 2),
            InvertedResidual(64, 64, 1, 2),
            InvertedResidual(64, 128, 2, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.fc = nn.Linear(128 * 6 * 6, out_shape[0])
        self.train_setup(prm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.fc(x)

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

# This is the utility function to automatically generate a unique model.
# Any given hyperparameter combo may produce a model too large or too slow.
# All models must run in under 2000ms (edge-friendly budget), and must fit
# within the given max_params limit. If you tune your model to reach the
# edge-bound performance in the most efficient way, this design review
# will likely result in a rating of "very good" or better.
# 
# If you're not familiar with the edge-friendly budget, a simple way to measure
# it is to run a single forward pass from the first layer to the end,
# using inputs of size [3, 32, 32] (channels-first). The overall model
# must finish the forward pass in under 2000ms.
# 
# It's important to experiment with your model design and budget to ensure:
# 1. The fastest-possible forward path: you may find the model runs faster
#    if you perform certain operations in a different order, or if you use
#    a pretrained block that is already optimized for edge-performance.
# 2. The lowest possible number of channels: for example, a block with
#    hidden_dim=24 may compute faster and use fewer channels than one with
#    hidden_dim=32.
# 
# The provided base_channels, base_depth, and divisor values allow you to
# define a block like <class> (e.g., <class>()). This is a UNIQUE design
# you can create, and you must create a new class from the provided name
# that does not exist in the environment. The block must also NOT exist
# as a Python built-in (e.g., builtins.int).
# 
# If you need insights into the base class (e.g. to see its source code),
# you can use the get_class_source() method: get_class_source(<class>)
# 
# NOTE: The provided divisor must be less than 1.0.
# 
# For example, the base block:
#   <class>: 174.381ms/56.076ms (cpu/gpu)
#   <target: max_time>=144.195ms (cpu/gpu)
# 
# You may calculate the lowest-dim channel output c:
#   c = int(base_channels * divisor)
# 
# You may calculate the total_blocks output (B) with the provided depth
# (D=1, 2, 3, 4, or 5) and divisor. For each stage (D-1, D, D+1),
# you must calculate the total_blocks output (B) for each block depth.
# 
# For example, for D=3 and divisor=0.4, you must design a block with:
#   * depth in {3, 4, 5} (e.g., depth=4)
#   * base_blocks output (B) in {3, 4, 5} (e.g., B=5)
#   * channels (c) in {8, 9, 11} (e.g., c=11)
# 
# The total_blocks (B) is the number of times you can repeat the block
# design within the max_params and edge_budget constraints.
# 
# The provided base_* values are the minimum channel counts and depth
# for blocks designed at the edge. The divisor controls your ability
# to design blocks with lower-channel-count and lower-depth blocks.
# 
# The provided base_* values are the minimum channel counts and depth
# for blocks designed at the edge. The divisor controls your ability
# to design blocks with lower-channel-count and lower-depth blocks.
# 
# The base_* values are the minimum channel counts and depth for blocks
# designed at the edge. For example, the base_* values for D=3 are:
#   base_channels=80, base_depth=2.5
# 
# This means the fastest edge-designed blocks have:
#   * channel counts in [80*divisor, 80]
#   * depth in [2.5, 3, 4]
# 
# You may create blocks with the minimum edge_* values. For example,
# you may use the fastest edge-* designed blocks (e.g., edge_*=24)
# for your entire design.
# 
# Your block's minimum channel output should be >= edge_* (e.g., >=24).
# 
# The edge-* values are the minimum channel counts and depth for blocks
# designed at the edge. For example, the edge_* values for D=3 are:
#   edge_channels=32, edge_depth=2.5
# 
# This means the fastest edge-* designed blocks have:
#   * channel counts in [32, 32*divisor]
#   * depth in [2.5, 3, 4]
# 
# You must NOT use these values directly in your design; you must use
# them to calculate the channel output of your blocks. For example,
# if divisor=.3 and edge_*=32, you must design blocks with channels
# in [32*divisor, 32].
# 
# If divisor=.3 and edge_*=32, you must design blocks with channels
# in [32*divisor, 32]. This is because divisor=.3 gives you