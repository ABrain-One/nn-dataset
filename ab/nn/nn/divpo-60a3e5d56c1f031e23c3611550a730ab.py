import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        hidden_dim = round(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # Pointwise
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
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
    def __init__(self, in_shape: dict, out_shape: dict, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            InvertedResidual(64, 64, 1, 2),
            InvertedResidual(64, 64, 1, 2),
            nn.MaxPool2d(2, 2),
            InvertedResidual(64, 128, 2, 4),
            InvertedResidual(128, 128, 1, 2),
            InvertedResidual(128, 128, 1, 4),
            InvertedResidual(128, 128, 1, 4),
            InvertedResidual(128, 128, 1, 4),
            InvertedResidual(128, 256, 2, 4),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        self.dropout = nn.Dropout(p=0.2)
        self.train_setup(prm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        B, C, H, W = x.shape
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: list) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

# Jump (paper: https://arxiv.org/abs/1808.01671):
#   Expansion: 1x1+3x3+1x1 20%, 3x3+3x3 30%, 1x1+3x3+1x1 50% (100% for stride).
#   InvertedResiduals (use stride=2 for 1x1+3x3+1x1, 1x1+5x5+1x1 for 3x3+3x3):
#     3x3+3x3 stride=2
#     1x1+5x5+1x1 stride=1
#   Bottleneck (32 3x3+3x3 stride=2+ 16 1x1+3x3+1x1 stride=1+ 16 1x1+3x3+1x1): 32->16->24->24->64->64.
#   Depthwise 1x1 convs replace 3x3s, 16->24, 24*2->48, 48*2->64.
#   Last 1x1+3x3+1x1 reduces 64->32->16.
#   Downsampling (downsample) 16->8, 8->4, 4->2, 2->1.
#   Repeated 8x8+2x2+4x4, 8x8+2x2+4x4+16.
#   Reduces 256 to 32 (8*8*8).
#   Input 32x32, output 8x8.
#   No depthwise convs in this variant.
#   Only 256-64/128/256 convs, no 128-64/64/128/128-128.
#   No SE blocks.
#   No F-attention, no 2nd/3rd path (0.125 vs 0.125 + 0.0625).
#   No g2/g3 (50.33 vs 72.85).
#   No 72-96-72.
#   No 64-128-192.
#   No 80-128-160.
#   No 40-40-80.
#   No 24-32-48.
#   No 16-24-32.
#   No 48-64-96.
#   No 24-32-48.
#   No 16-24-32.
#   No 64-64-128.
#   No 32-32-64.
#   No 16-16-32.
#   No 256-128-256.
#   No 512-128-512.
#   No 32-64-128-64.
#   No 16-32-64-32.
#   No 112-256-256-112.
#   No 112-256-112.
#   No 64-64-128-128-128-128-64-64.
#   No 128-64-128-128-128-128-128-128-128-128-128-128-128-128.
#   No 128-64-128-128-128-128-128-128-128-128-128-1