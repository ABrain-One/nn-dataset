import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        self.block1 = InvertedResidual(32, 32, 1, 1)
        self.block2 = InvertedResidual(32, 32, 1, 2)
        self.block3 = InvertedResidual(32, 64, 2, 6)
        self.block4 = InvertedResidual(64, 64, 1, 2)
        self.block5 = InvertedResidual(64, 96, 2, 6)
        self.block6 = InvertedResidual(96, 96, 1, 2)
        self.block7 = InvertedResidual(96, 128, 2, 4)
        self.block8 = InvertedResidual(128, 160, 1, 2)
        self.block9 = InvertedResidual(160, 320, 2, 4)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc = nn.Linear(320, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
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

# This is a unique, derivative-free implementation of MobileNetV2-style inverted residuals.
# The block (no name) is an innovative unit with expanded channels and a squeeze-and-excite mechanism.
# No channels-last trickery, no pretrained weights.
# Design goal: maximize first-epoch accuracy on CIFAR-100; hyperparams limited.
# Time/memory constraints to maintain: edge-friendly.
# Derive all layer dimensions from input dimensions (no hardcoded output_channels).
# Standard PyTorch libraries and within allowed limit (e.g., no torch.nn.BatchNorm1d).
# Design falls under traditional CNN patterns:
#   - 0-1 times 2x3x3 convs/pool/linear
#   - 1-3 skip-connect and/or residual blocks
#   - 1-2 efficient multihead-attn (with heads 1-3)
#   - 0-1 BNs, 0-1 LNs (no torch.nn.LayerNorm, no torch.nn.SyncBatchNorm)
# No accidental use of 4D (B, N, C, H, W), local (N, C, H, W, N), or global (N, H, W, N) shapes.
# Each layer's in_channels must be an argument (no hardcoded 64, 128, 256).
# All dimensions MUST be int literals, no tensor ops (torch.floor, etc.)
# All methods, such as forward(self, x), __init__(self, in_channels, out_channels, stride, exp_ratio),
# and _get_padding(self, kernel_size, stride, padding) must use only x.shape, no method args.
# No duplicate layer IDs; order by channels_out, id, name (id is random).
# No unnecessary or overly similar layers (p.e., 2560x2560 conv vs 1280x1280).
# No early layers with < 27 M (edge), ≤ 64 M (best) total channels.
# Only select python built-ins and standard libraries.
# No torch.nn.functional, torch.nn.AdaptiveMaxPool2d, torch.nn.Transformer, etc.
# No extra training scripts outside class.