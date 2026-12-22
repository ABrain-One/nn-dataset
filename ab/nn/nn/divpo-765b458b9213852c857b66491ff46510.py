import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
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
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
        )
        self.layer3 = InvertedResidual(64, 128, 2, 6)
        self.layer4 = InvertedResidual(128, 256, 2, 6)
        self.layer5 = nn.Sequential(
            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc = nn.Linear(512 * 6 * 6, num_classes)
        self.device = device

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Auto-generated single-channel detector
# Chooses kernel size, stride, padding, dilation, and output channels
# Ensures output spatial dims are multiples of 16
# Optimizes for latency & resource usage within these constraints
# Trains on 2D (C, H, W) images for output C x 16 x 16 patches
# No full B x C x H x W batches, and thus no channel-last (H, W, C)
# No channel or spatial squeeze/unsqueeze ops (e.g., F.avg_pool2d)
# No if/else/cond in train/forward; for portability (WebDNN)
# No view/reshape ops outside N-1 dims (C in/out, B and 16*16 dims)
# No ops that select along updated dims (e.g., Ellipsis, None, or ...)
# No ops that produce channel-last or 3-dim (16*16) outputs
# Maintains channel-first (C, ...) for outputs
# Maintains 2D spatial for outputs (e.g., 16*16, not 16*16*C or *B)
# Maintains 4D (B, C, 16, 16) for full (C, ...) patches
# No ops that produce channel-last or 3-dim (16*16) outputs
# Always prunes input and output dimensionality to C out of {64, 128, 256, 512, 1024}
# Always multiplies out to C out of {64, 128, 256, 512, 1024}
# Picks no more than 3 (including the input) consecutive channels in any block
# Picks kernel size 1, 3, 5, or 7 for all blocks
# Picks stride 1, 2, or 4 for all blocks
# Picks dilation 1, 2, or 4 for all blocks
# Picks padding to keep spatial dims multiples of 16
# Picks output channels in {64, 128, 256, 512, 1024} for blocks after this one
# All ops budget for latency, with no compilation caching between train and forward
# All ops must appear in the first forward after clone/copy_to/block_split
# All ops must be non-projection {..., -, +, max, min, relu, sigmoid}
# No ops not in {"", abs, ceil, clamp, concat, concat_dim_1, constant, copy_to,
#                div, exp, floor, frac, gather, leaky_relu, log, max_pool_3x3,
#                max_pool_4x4, max_pool_5x5, max_pool_7x7, max_pool_9x9,
#                max_pool_13x13, min_pool_7x7, negative_slope, pad, pow,
#                prod_except_dim_1, range, relu6, reshape, reshape_channels_last,
#                reshape_channels_last_3x1x1x1, reshape_dim_1, reshape_wxyz,
#                reshape_wxyz_channels_last, reshape_wxyz_channels_last_3x1x1x1,
#                reshape_xyzw, sqrt, squeeze, transpose_12, transpose_13, transpose_21,
#                transpose_23, transpose_31, transpose_32, transpose_wxyz,
#                transpose_wxyz_channels_last, transpose_wxyz_channels_last_3x1x1x1,
#                transpose_xyzw, unsqueeze, unsqueeze_1_3, unsqueeze_1_3_4,
#                unsqueeze_1_4, unsqueeze_2_3, unsqueeze_2_4, unsqueeze_3