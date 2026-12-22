import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.block(x)
        out += self.downsample(residual)
        out = nn.ReLU(inplace=True)(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.in_channels = 64
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(512, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

# This is the edge device with the following specifications:
#   Processor: ARMv7
#   RAM: 500MB
#   Constraints:
#     * latency budget: tight
#     * computational budget: up to 500000 total parameters
#     * memory budget: up to 500MB
#   Expected workload: moderate (some users may see up to 10% of the screen during initial setup)
#   OS: Debian GNU/Linux 9 (stretch)
#   Python packages installed:
#     * Pillow (>= 8.2.0)
#     * requests (>= 2.23.0)
#     * torch (>= 1.7.1)
#     * torchvision (>= 0.8.2)
#   Goal: optimize for minimal latency while maintaining a quality user experience.

# Auto-generated model specification (do not modify):
# Model may employ:
#   * kernel_size <= 5
#   * stride <= 2
#   * hyper-parameters (learning_rate, momentum)
#   * batch_norm
#   * activation functions: ReLU
#   * NO: batchnorm, groupnorm, layernorm, hard-swish, sigmoid, mish, se-block, or any other block beyond blocks below
#   * block set: InvertedResidual, InvertedResidualV2, InvertedResidualSe, InvertedResidualAttn, InvertedResidualDrop
#   * ATTENTION: block must have 2nd-last self-attention (attention happens after 2nd-to-last layer reduction)
#   * add <= 2 operations outside block: add, cat, concat, permute
#   * prefer models that edge-device latency budget is under 2000 microseconds (0.2 seconds)
#   * prefer most efficient shapes (channel <= 24, groups <= 12, down-sample <= 16)
#   * PARAMETER budget: no more than 500000 total (all types of params: value, kernel, bias, embedding)
#   * MEMORY budget: up to 500MB for trainable value parameters
#   * GRADUALLY UNROLL (up to) LAST 10 BLOCKS (either 1-cell or 2-cell variants, as per block_type parameter).
#   * REQUIRED METHODS:
#     * forward(self, x)
#     * train_setup(self, prm)
#     * learn(self, train_data)
#     * supported_hyperparameters(self) (which returns a list, like [‘lr’, ‘momentum’, ‘dropout’])
#     * REQUIRED MODEL METRICS (to allow evaluation):
#       * mode = ‘min’
#       * name = ‘learning_rate’
#       * value (resultant of this code)

# Required for analysis and generation:
#   * block_type: ‘attn’, ‘attn_v2’, ‘attn_se’, ‘attn_attn’, ‘attn_drop’
#   * use_attn: attn_attn.
#   * attn_layer: ‘attention’, ‘attn_drop’, ‘attn_drop_v2’
#   * use_drop: True, False (depends on in_shape)

# Dependencies (no random, no tqdm, no typing):
#   import torch
#   import math
#   from typing import Optional, Union, List
#   from typing import Optional, Callable

# Single-file block library (any unused or used by other blocks is an error):
#   class InvertedResidual(nn.Module):
#       _all_verisons = ['attn', 'attn_v2', 'attn_se']
#       _all_types = ['attn', 'attn_v2', 'attn_se', 'attn_attn', 'attn_drop']
#       _drop_types = ['', 'v2', '_drop', '_drop_v2']
#       _attn_types = ['', '_attn', '_attn_se']
#       _attn_drop_types = ['', '_drop', '_drop_v2']
#       _v2_types = ['v2', '_attn_v2', '_attn_se_v2', '_attn_drop_v2']

#       def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, expand_ratio=4,
#                    attn_layer=None, attn_kwargs=None):
#         super().__init__()
#         self.out_channels = out_channels
#         self.stride = stride
#         self.attn_layer