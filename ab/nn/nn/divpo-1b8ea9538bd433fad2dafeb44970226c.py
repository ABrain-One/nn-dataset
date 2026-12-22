import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# This is the block you need to design, and it MUST produce a valid
# PyTorch module with the given input/output requirements.
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

# This is how the block is used in the Net class:
# ... (Net class definition) ...
# Inside Net.__init__():
# ...
# Repeat for each block, adjusting in_channels and out_channels as needed:
# self.layer1 = self._make_layer(in_channels, 64, 2, kernel_size=3, stride=1, padding=1)
# ...
# _make_layer(self, in_channels, out_channels, blocks, **block_kwargs):
#     layers = []
#     for i in range(blocks):
#         if i == 0:
#             layers.append(Block(in_channels, out_channels, **block_kwargs))
#         else:
#             layers.append(Block(out_channels, out_channels, **block_kwargs))
#     return nn.Sequential(*layers)
# ... (Net class must end here) ...

# The final layer count (sum(out_channels)) must be <= 500000.
# The average width (mean(out_channels)) must be <= 32.

# Optimize the block design to meet the complexity constraints.
# The resulting block must be less than or equal to 65536 parameters
# (inclusive of all layer weights and biases).
# Use standard layers only; do not use any of the following:
# - AdaptiveAvgPool1d, AdaptiveAvgPool2d, AdaptiveAvgPool3d
# - AlphaDropout, BatchNorm1d, BatchNorm2d, BatchNorm3d, GroupNorm
# - InstanceNorm1d, InstanceNorm2d, InstanceNorm3d
# - LayerNorm (may be used if it's implemented by the target class)
# - Linear, MaxPool1d, MaxPool2d, MaxPool3d, ReLU
# - ReLU6, SELU, ELU, PReLU, Sigmoid, Tanh, Softplus, Softshrink
# - Dropout, GaussianNoise
# - Embedding, EmbeddingBag
# - TransformerEncoderLayer, TransformerDecoderLayer
# - TransformerEncoder, TransformerDecoder
# - Transformer, TransformerBase
# - GaussianFourierProjection, MultiheadAttention
# - LinearAttention, Attention
# - Transformer2DModel, Transformer2DModel
# - GCNConv, GATConv, GCN2Conv, SAGEConv
# - APPNP, GCN2Conv, GCNConv, GATConv, SAGEConv
# - GATConv, GCN2Conv, GCNConv, GINConv, SGConv
# - CGConv, APPNP, PNAConv, GATConv, GCN2Conv
# - GINConv, GCNConv, GATConv, GCN2Conv, SAGEConv
# - SAGEConv, APPNP, GCN2Conv, GCNConv, GINConv
# - GCN2Conv, GATConv, GCNConv, GCN2Conv, SAGEConv
# - SAGEConv, GCN2Conv, GCNConv, GINConv, GATConv
# - GATConv, GCN2Conv, GCNConv, SAGEConv, GINConv
# - GINConv, GCN2Conv, GCNConv, GATConv, SAGEConv
# - GCN2Conv, GCNConv, GATConv, SAGEConv, GINConv
# - GINConv, GCNConv, GATConv, SAGEConv, GCN2Conv
# - SAGEConv, GINConv, GCNConv, GATConv, GCN2Conv
# - GCN2Conv, SAGEConv, GINConv, GCNConv, GATConv
# - GATConv, SAGEConv, GINConv, GCNConv, GCN2Conv
# - GCN2Conv, GATConv, SAGEConv, GINConv, GCNConv
# - GCNConv, GATConv, SAGEConv, GINConv, GCN2Conv
# - GCN2Conv, GCNConv, GATConv, SAGEConv, GINConv
# - GINConv, GCNConv, GATConv, SAGEConv, GCN2Conv
# - GCN2Conv, GINConv, GCNConv, GATConv, SAGEConv
# - GCNConv, GINConv, GATConv, SAGEConv, GCN2Conv
# - GCN2Conv, GCNConv, GINConv, GATConv, SAGEConv
# - GCNConv, GINConv, GATConv, GCN2Conv, SAGEConv
# - GCNConv, GATConv, GINConv, GCN2Conv, SAGEConv
# - GCNConv, GATConv, GINConv, SAGEConv, GCN2Conv
# - GATConv, GINConv, SAGEConv, GCN2Conv, GCNConv
# - GCN2Conv, GATConv, GINConv, SAGEConv, GCNConv
# - GCNConv, GATConv, GINConv, SAGEConv, GCN2Conv
# - GCN2Conv, GINConv, GCNConv, GATConv, SAGEConv
# - GCNConv, GATConv, GINConv, GCN2Conv, SAGEConv
# - GCNConv, GATConv, GINConv, SAGEConv, GCN2Conv
# - GCNConv, GATConv