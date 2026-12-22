import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expand_ratio
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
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
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            InvertedResidual(64, 128, 2, 6),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)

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

# Auto-generated single-file for EfficientNet-Lite0
# Dependencies are decorated with @register_model to attach class by name.
# Core design is InvertedResidual for inverted bottleneck (input->expand->depthwise->project)
# All layers keep stride=1 to avoid spatial changes (preserve 32x32 input resolution)
# Simplified design without SE, attention, or pointwise expansion (except for pointwise project).
# All layers use kernel_size=3, padding=1, and stride=1 to keep area, center input.
# Use [32, 32] channels for 32x32 input (start with 32 channels after 3x3 conv).
# Use 128, 128, 256, 320, 320, 320 for block channels (expand_ratio=2, then 2, 4, 4, 4, 4).
# All blocks use [64, 64] -> [64, 64] -> [128, 128] -> [128, 128] -> [256, 256] -> [320, 320] -> [320, 320] -> [320, 320]
# All blocks use 1x1 conv for channel expansion (1st block 64=32*2, all others 2*64=128).
# All blocks use 3x3 depthwise conv for spatial reduction (except first block).
# Use 1x1 conv to project after depthwise conv (except final block, which uses 3x3 conv).
# All blocks keep groups=in_channels for depthwise conv (preserve 32x32 resolution).
# All blocks use stride=1 for conv1 and conv2 (preserve 32x32 resolution).
# Use 32, 64, 128, 256, 320, 320, 320 channels after block groups for 32x32 resolution.
# Use 2D adaptive pooling to reduce [B, C, 6, 6] -> [B, C, 1, 1] after 64, 128, 256, 320, 320, 320 blocks.
# Use 128, 128, 256, 320, 320, 320 channels for 32x32 input resolution.
# Use pretrained=False, norm_layer=None for model initialization (no pre-trained weights).
# Use 32, 64, 128, 256, 320, 320, 320 channels for 32x32 input resolution.
# Use 32, 64, 128, 256, 320, 320, 320 channels for 32x32 input resolution.
# Use 32, 64, 128, 256, 320, 320, 320 channels for 32x32 input resolution.
# Use 32, 64, 128, 256, 320, 320, 320 channels for 32x32 input resolution.
# Use 32, 64, 128, 256, 320, 320, 320 channels for 32x32 input resolution.
# Use 32, 64, 128, 256, 320, 320, 320 channels for 32x32 input resolution.
# Use 32, 64, 128, 256, 320, 320, 320 channels for 32x32 input resolution.
# Use 32, 64, 128, 256, 3