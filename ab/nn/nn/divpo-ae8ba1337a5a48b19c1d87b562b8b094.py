import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(in_channels, 64, 3, 2, 1),
            Block(64, 128, 3, 2, 1),
            Block(128, 256, 3, 2, 1),
            Block(256, 512, 3, 2, 1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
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

# EfficientNet-style search space
#   block_types: ResBlock, GhostBlock, InvertedResBlock
#   repeats: [2, 3, 4, 4, 3, 2] (6 groups, sum=16)
#   width_mults: [0.5, 0.75, 0.875, 1.0, 1.375, 1.75] (6 groups, sum=10.0)
#   stem_width: 16, 24, 32, 48, 64, 72
#   downsample: True, False
#   global_k: 5, 7, 11, 13, 17
#   se_ratio: 0.25, 0.5

# Target: achieve best single-path accuracy with no pruning.
# Strategy: optimize block configs for fast convergence.
# Rules:
#   - Use at most 6 blocks of each block type.
#   - Keep width_mults ≤ 1.0.
#   - stem_width ≤ 32.
#   - Use at most 2 downsampled blocks.
#   - global_k ≤ 7.
#   - se_ratio ≤ 0.5.
#   - Include an SE block if se_ratio > 0.

# Guidelines:
#   - Focus on block config (repeats, width_mults) for fast convergence.
#   - Prefer block types that minimize latency (GhostBlock < ResBlock < InvertedResBlock).
#   - Combine blocks with unique patterns:
#     - (GhostBlock+InvertedResBlock) or (InvertedResBlock+GhostBlock) — 2x12 <= 24
#     - (InvertedResBlock+ResBlock) or (ResBlock+InvertedResBlock) — 2x10 <= 20
#     - (ResBlock+GhostBlock) or (GhostBlock+ResBlock) — 2x6 <= 12
#   - Try edge-efficient patterns:
#     - (InvertedResBlock+ResBlock+GhostBlock) or (ResBlock+GhostBlock+InvertedResBlock) — 3x8 <= 24
#     - (ResBlock+GhostBlock+GhostBlock) or (GhostBlock+GhostBlock+ResBlock) — 3x6 <= 18
#     - (InvertedResBlock+GhostBlock+GhostBlock) or (GhostBlock+GhostBlock+InvertedResBlock) — 3x8 <= 24
#   - Use at most 4 blocks in each path.
#   - Explore block widths (e.g., [16, 24, 32] × [0.5, 0.75, 0.875, 1.0]).
#   - Test SE blocks with ratios (se_ratio=[0.25, 0.5]).
#   - Minimize path lengths while maintaining the total block count.

# Analysis:
#   - Single-group repeats: [2, 3, 4, 4, 3, 2] (sum=16)
#   - Width_mults: [0.5, 0.75, 0.875, 1.0, 1.375, 1.75] (sum=10.0)
#   - Suggested block counts:
#     - ResBlock: [3, 4, 4, 3, 2, 2] (sum=18)
#     - GhostBlock: [3, 4, 4, 3, 2, 2] (sum=18)
#     - InvertedResBlock: [3, 4, 4, 3, 2, 2] (sum=18)
#   - Min widths:
#     - ResBlock: 16, 22, 24, 28, 32, 34
#     - GhostBlock: 16, 22, 24, 28, 32, 34
#     - InvertedResBlock: 16, 22, 24, 28, 32, 34
#   - Width_mults × min_widths: [8, 14, 16, 20, 24, 26]
#   - Consider edge-efficient patterns:
#     - (GhostBlock+InvertedResBlock+GhostBlock) — 3x8 <= 24
#     - (InvertedResBlock+GhostBlock+GhostBlock) — 3x8 <= 24
#     - (GhostBlock+GhostBlock+InvertedResBlock) — 3x8 <= 24
#     - (GhostBlock+InvertedResBlock+ResBlock) — 3x8 <= 24
#     - (GhostBlock+InvertedResBlock+GhostBlock) — 3x8 <= 24
#     - (GhostBlock+GhostBlock+ResBlock) — 3x6 <= 18
#     - (GhostBlock+GhostBlock+GhostBlock) — 3x6 <= 18
#     - (InvertedResBlock+GhostBlock+GhostBlock) — 3x8 <= 24
#     - (GhostBlock+GhostBlock+GhostBlock) — 3x6 <= 18
#     - (GhostBlock+GhostBlock+GhostBlock) — 3x6 <= 18
#     - (GhostBlock+GhostBlock+GhostBlock) — 3x6 <= 18
#     - (GhostBlock+GhostBlock+GhostBlock) — 3x6 <= 18
#     - (GhostBlock+GhostBlock+GhostBlock) — 3x6 <= 18
#     - (GhostBlock+GhostBlock+GhostBlock) — 3x6 <=