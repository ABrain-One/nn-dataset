import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128-32
            # e.g. nn.Sequential(
            #     nn.Conv2d(32, 32, kernel_size=1, bias=False),
            #     nn.BatchNorm2d(32),
            #     nn.ReLU(inplace=True),
            #     nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     nn.Conv2d(128, 32, kernel_size=1, bias=False),
            #     nn.BatchNorm2d(32)
            # )
            # ... repeat blocks as needed ...

            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(32 * 6 * 6, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Edge-friendly max param count: 500000
# Target total latency (measure: avg forward time on Apple M1 after first batch): <= 0.003897632 seconds
# Choose architecture components based on that bound.

# Analysis:
#   Target latency / batch    = 0.003897632 seconds / 1.0 = 0.003897632 seconds per batch
#   Transfer time (estimate)  = 0.001 * 0.003897632 = 0.000003897632 seconds
#   Processing time budget    = 0.003897632 - 0.000003897632 = 0.0038937343679999996 seconds
#   Edge-friendly max op count = 500000

# Design constraints:
#   Total params               <= 500000
#   Replica MACs (includes all) <= 500000
#   Any op's out_channels      <= 128 (prevents large group norms)
#   All layer strides           <= 2 (prevents large kernels)
#   Group count in InvertedRes <= 16 (prevents large group norms)
#   Any op's input/output height/width
#     <= 6 (matches stem+maxpool6)

# Desired layer patterns (supports multi-pass):
#   InvertedRes (d, n, out)    (e.g. 1, 3, 32-128-32)
#   ResBlock (out, rep, skip, d)  (e.g. 32, 2, True, 1)

# Resource analysis:
#   Out channels:
#     - Target <= 128 (prevents large group norms)
#     - Choices: 32, 64, 128
#   Stride: target <= 2 for large kernels
#   Group count in InvertedRes <= 16 (prevents large group norms)
#   Loop repeat count by complexity:
#     - d=1, n=3 -> 3 repeat blocks (32-128-32)
#     - d=2, n=2 -> 2 repeat blocks (64-128-64)
#     - d=2, n=3 -> 3 repeat blocks (64-128-64, then 128-256-128)

# Design approach:
#   Target max average time per-op after batch (0.0038937343679999996 / 1.0) <= 0.0038937343679999996 seconds/op.
#   Choose architecture components based on that bound.

# Example of approximately equal-height/width block (review for d, n, out):
# InvertedRes (d=1, n=3, out=32-128-32):
#   In: 32x32x3 -> Out: 32x32x128
#   32-128-32-MP2-32
#   Total params: 3 * (1/2 * 3 * 32 * 128 + 128 + 32) + 128 = 38912
#   Ops budget <= 500000, params within budget.

# Validate no larger group norms (any out_channels per block >= 128):
#   - out_channels <= 128
#   - No group count >= 17 (prevents 17*32=544 or 17*64=1088 in InvertedRes)

# Estimate final params below limit.