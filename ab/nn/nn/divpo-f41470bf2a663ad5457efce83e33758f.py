import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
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
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
            nn.AdaptiveAvgPool2d(6)
        )
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, data_roll):
        self.train()
        for batch in data_roll:
            (x, y) = (item.to(self.device) for item in batch)
            self.optimizer.zero_grad()
            out = self.forward(x)
            loss = self.criteria(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Auto-generated single-stage SSD-like backbone with inverted residual blocks
# (see InvertedResidual class above). This backbone is designed for fast
# inference, thus it is possible to use depthwise convolutions (groups=in_channels).
# The main idea is to use pyramid pooling and depthwise convolutions to extract
# efficient feature maps.
#
# Final layer-wise design (channel and stride numbers) are subject to a latency budget:
# we're allowed to use up to 7200 MACs per block, and block's output channels
# are limited to 48. All layers are also required to have a stride of 16 for
# feature maps they produce.
#
# Note: this design aims for an edge-friendly latency (90-110ms on current
# edge-deployed devices). The actual latency might vary depending on the
# device and its bottlenecks.
#
# 1. Initial layers:
#   - 3x3 conv (32, stride=2, padding=1)
#   - BatchNorm, ReLU6
#   - 3x3 conv (32, stride=2, padding=1)
#   - BatchNorm, ReLU6
#   - 3x3 conv (32, stride=1, padding=1)
#   - BatchNorm, ReLU6
#   - 3x3 depthwise conv (32, stride=2, padding=1)
#   - BatchNorm, ReLU6
#
# 2. Pyramid Pooling Module:
#   - 1x1 conv (32, stride=1, padding=1)
#   - BatchNorm, ReLU6
#   - 3x3 depthwise conv (32, stride=1, padding=1)
#   - BatchNorm, ReLU6
#   - 1x1 conv (32, stride=1, padding=1)
#   - BatchNorm, ReLU6
#   - 1x1 conv (32, stride=2, padding=0)
#   - BatchNorm, ReLU6
#
# 3. Inverted residual blocks:
#   - 3x3 depthwise conv (32, stride=1, padding=1)
#   - BatchNorm, ReLU6
#   - 3x3 depthwise conv (32, stride=1, padding=1)
#   - BatchNorm, ReLU6
#   - 3x3 depthwise conv (32, stride=1, padding=1)
#   - BatchNorm, ReLU6
#
# 4. 1x1 conv (32, stride=2, padding=0)
# 5. GlobalAvgPool
# 6. Dropout (0.2)
# 7. Linear (32)
#
# 7200 MACs <= 32 * 4 * 32 * 32 <= 4096 per block
#           <= 32 * 32 * 32 * 32 <= 32768 per layer (if 32 is the max channel)
# 32 (channel) <= 48 (max channel limit)
# 16 (stride) <= 16 (target)
#      32 * 32 * 32 * 32 <= 32768 (per-layer limit)
# 7200 MACs <= 32 * 4 * 32 * 32 <= 4096 per block
# 48 (max channel limit) <= 32768 (per-layer limit)
#
# Expected channel-wise output size (after the first conv):
# [1, 32, 16, 16] (NCHW)
# (Note: 32 (NCHW[1]) must be less than or equal to 48,
# 16 (NCHW[2]) must be divisible by 16,
# 16 (NCHW[3]) must be divisible by 16)
#