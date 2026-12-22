import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=in_channels),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1),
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
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 6),
            InvertedResidual(64, 128, 2, 6),
            InvertedResidual(128, 128, 1, 6),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, out_shape[0])
        self.train_setup(prm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Organization-approved densify+relu pattern. Target avg delay under 800 us.
# Adaptively fuse all 2D -> 2D for latency. Empirically, (2+kernel-1) / stride
# yields the densest sampling and avoids edge rounding bugs.
# Core-based formulas:
#   out_h = (ih + s - k + 1) / 2
#   out_w = (iw + s - k + 1) / 2
#   ph = ((out_h - 1) * 2 + k - s)
#   pw = ((out_w - 1) * 2 + k - s)
#
# 2D->2D cases (target max/min delay under 799 us):
#
#   [0] 500000n  2.20% 5C  3D     32  32  12 12  (135, 135)  2.21    3x3_2
#     [1]   0.00%  5C   0.0%  3D     32  32   4  4  (136, 136)  2.21    3x3_2
#   [2] 500000n  2.20% 5C  3D     32  64  12 12  ( 68, 135)  2.43    3x3_2
#     [3]   0.00%  5C   0.0%  3D     32  64   4  4  ( 69, 136)  2.43    3x3_2
#   [4] 500000n  2.20% 5C  3D     32  32  12 12  (135, 135)  2.21    3x3_3
#     [5]   0.00%  5C   0.0%  3D     32  32   4  4  (136, 136)  2.21    3x3_3
#   [6] 500000n  2.20% 5C  3D     32  64  12 12  ( 68, 135)  2.43    3x3_3
#     [7]   0.00%  5C   0.0%  3D     32  64   4  4  ( 69, 136)  2.43    3x3_3
#   [8] 500000n  2.20% 5C  3D     32 128  12 12  ( 34, 135)  2.66    3x3_2
#     [9]   0.00%  5C   0.0%  3D     32 128   4  4  ( 35, 136)  2.66    3x3_2
#
# 2D->1D cases (target max/min delay under 799 us):
#
#   [0] 500000n  2.20% 5C  3D     32  32  12 12  (135, 135)  2.21    3x3_2
#     [1]   0.00%  5C   0.0%  3D     32  32   4  4  (136, 136)  2.21    3x3_2
#   [2] 500000n  2.20% 5C  3D     32  64  12 12  ( 68, 135)  2.43    3x3_2
#     [3]   0.00%  5C   0.0%  3D     32  64   4  4  ( 69, 136)  2.43    3x3_2
#
# Core (135,135) [0] 480us 5C 32 12 12 3x3_2.21_0:  (3, 32, 12, 12)  ->  (32, 12, 12, 32)
# Core (136,136) [1] 480us 5C 32 12 12 3x3_2.21_1:  (3, 32, 12, 12)  ->  (32, 12, 12, 32)
# Core ( 68,135) [2] 480us 5C 32 12 12 3x3_2.43_2:  (3, 32, 12, 12)  ->  (32, 12, 12,