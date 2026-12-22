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
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(
            #     Block(32, 32, 3, 1, 1, 1),
            #     Block(32, 32, 3, 1, 1, 1),
            # )

            # Final adaptive average pooling and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 500),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(500, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (
            nn.CrossEntropyLoss().to(self.device),
        )
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

# Helper Block (Inverted Residual Block)
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, out_stage):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.expand_ratio = expand_ratio
        self.out_stage = out_stage
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            hidden_dim = in_channels * expand_ratio
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
            self.in_channels = hidden_dim
        layers.extend([
            nn.Conv2d(self.in_channels, self.in_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=self.in_channels, bias=False),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU6(inplace=True)
        ])
        if not self.out_stage:
            layers.extend([
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Design principles:
# - Use standard layers only.
# - Keep the model small (params <= 500000).
# - Optimize for fast inference (e.g., few MACs, few pre/post-op instructions).
# - Attempt to make the largest block by design.

# Derived design constraints from the prompt and resource limitations:
# - Param limit: params <= 500000
# - Edge-friendly latency budget: tight
# - Standard layers only
# - No pretrained weights
# - Input shape Derived from in_shape as (batch, channels, height, width): in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]

# Design Guidelines:
# - Focus on minimizing the number of MACs and the number of pre/post-processing instructions.
# - Choose kernel sizes and expand ratios that are fast to conv and bottleneck.
# - Optimize for the largest possible block first.
# - The largest block should:
#   - Have the most out_channels after expansion.
#   - Have the largest possible kernel_size under the param limit.
#   - Have as close to 1x1 convs as possible.
# - Larger blocks are better for making fewer, larger residuals that combine with stride 2 blocks to form high-res features.

# Analysis:
# - The largest 3x3 kernel will have 9 * in_channels * out_channels weights, plus 1 * in_channels bias.
# - The 1x1 expand kernel will have 1 * in_channels * expand_channels weights, plus 1 * in_channels bias.
# - The 1x1 reduce kernel at the end of the block will have 1 * expand_channels * out_channels weights, plus 1 * out_channels bias.
# - The total weight count is:
#   - 9 * in_channels * out_channels (3x3)
#   - 1 * in_channels * expand_channels (1x1 expand)
#   - 1 * expand_channels * out_channels (1x1 reduce)
#   - 2 * out_channels (BatchNorm before and after the 1x1 reduce)
#   - The sum of these must be less than or equal to 500000:
#     9 * in_channels * out_channels + 1 * in_channels * expand_channels + 1 * expand_channels * out_channels + 2 * out_channels <= 500000
#   - This is the constraint we must satisfy when designing the largest block.

# Example MAC calculation for a 3x3 block with expand_ratio=1 (no expansion):
# - 3 * 3 * in_channels * out_channels = 9 * in_channels * out_channels MACs per feature map (out_channels features).
# - Total MACs for one output feature (across all channels) is:
#   9 * in_channels * out_channels * height * width.
# - The product height * width is the number of elements in an output feature map.
# - Therefore, the total MACs for all output features is:
#   9 * in_channels * out_channels * height * width * out_channels.

# The design goal is to find the largest block that satisfies the weight constraint and has the most MACs per element.

# Analysis of resource and latency trade-offs:
# - Larger blocks (more channels, larger kernels) will have more weights and more MACs.
# - Larger blocks will also have more pre/post-processing instructions (e.g., batch norm ops).
# - The edge-friendly latency budget means we need to minimize pre/post-processing and maximize MACs within the block.
# - The block should be designed to use as few 1x1 convs as possible, preferring 3x3 and 5x5 kernels for both expansion and reduction.
# - The block should aim for the highest possible out_channels after expansion to make larger residuals.
# - The block should have the largest possible kernel_size under the weight constraint (e.g., 5x5 or 3x3 with expansion)