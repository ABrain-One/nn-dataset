import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        hidden_dim = round(in_channels * expand_ratio)
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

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
            InvertedResidual(32, 32, stride=2, expand_ratio=3),
            InvertedResidual(32, 64, stride=2, expand_ratio=3),
            InvertedResidual(64, 128, stride=2, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])
        self.train_setup(prm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x.flatten(1))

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

# This is the code that will be used to train the model. Please ensure that it is correct.
# Please check that it is compatible with the model above.
# Please ensure that the following helper classes are compatible with the model above.
# This includes class methods, parameters, and return values.
# Note: The above model may have unexpected behavior if there are unreachable
# branches or unimplemented class methods.
#
# The following classes are used to implement the model above:
# - AttributeExtractor (provided to extract attributes)
# - ResourceInfo (provided to indicate resource usage)
# - SpecialKernel (optional, used only by SpecialKernel0)
#
# Please provide a complete implementation for the following classes:
#
# Possible SpecialKernel0 implementation (does not need to work for other shapes):
# The goal is to implement a 2D kernel (2, 1) or (1, 2) that applies a
# custom function to the last dimension of the input.
#
#     class SpecialKernel0(nn.Module):
#         def __init__(self, rank):
#             super().__init__()
#             self.conv = nn.Conv2d(rank, rank, (1, 2), stride=1, padding=0, bias=False)
#             self.pool = nn.AdaptiveAvgPool2d((1, None))
#
#         def forward(self, x):
#             return self.pool(self.conv(x))
#
# This implementation should implement a custom padding function (or use a
# compatible existing one), and perform a non-trivial transformation of
# the input data in the forward function.
#
# The following function signature can be used to test your implementation:
# def is_valid_kernel_shape(k1, k2) -> bool: return True
# This function should return True for valid kernel shapes (k1, k2)
# and False for shapes that would result in an invalid kernel.
# The given shape must be compatible with a (N, C, H, W) input,
# and must result in a 2D output that can be broadcasted with (N, C).
# If the shape is valid, the resulting kernel should apply a non-linear
# transformation to the last dimension of the input tensor.
#
# Examples of valid shapes include: (1, 2), (2, 1), (1, 3), (3, 1), etc.
# Examples of invalid shapes include: (1, 1), (2, 2), (1, 4), (4, 1), etc.
# If you are unsure, it is recommended to return False and avoid an exception.
# You may use torch.nn.functional.unfold to validate your shapes,
# but be aware that the output will be flattened in (C, H*W) order.
# You can use a dummy module that returns a simple 2D tensor (e.g. [1, 2])
# to check if your implementation is correct.
#
# To validate your implementation, the above model will pass a 5-channel
# tensor of shape (B, C, H, W) through your kernel with shape (k1, k2).
# The resulting 2D tensor must have a shape of (B, k1*k2) and must not
# contain any NaNs or Infs. If the output tensor is valid, your implementation
# will be considered correct.