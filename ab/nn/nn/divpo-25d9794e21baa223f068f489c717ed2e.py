import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, use_bn):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]

        # Use use_bn=True (or prm.get('weight_decay', False)) to match the following:
        # 1. Dropout (if present in prm) and its ratio;
        # 2. Weight_decay (if present in prm);
        # 3. Bias in the last Linear layer.
        # The net SHOULD use BatchNorm2d (BatchNorm1d) or the provided `in_channels` argument, and SHOULD NOT use SyncBatchNorm or SyncBatchNorm1d.
        self.block_1 = Block(in_channels, 32, use_bn=True)
        self.block_2 = Block(32, 64, use_bn=True)
        self.block_3 = Block(64, 128, use_bn=True)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(prm.get('dropout', 0.0)) if 'dropout' in prm else nn.Identity()

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes, bias=prm.get('weight_decay', False) is False)
        )

    def forward(self, x):
        x = self.block_1(x)
        x = self.pool(x)
        x = self.block_2(x)
        x = self.pool(x)
        x = self.block_3(x)
        x = self.pool(x)
        x = self.dropout(x)
        return self.classifier(x)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.to(self.device)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()
            self.optimizer.step()
            self.optimizer.step()

# Implementation-specific build/prune/tune functions:
# build(in_channels, num_classes): return the constructed module <= 500000 params.
# prune(net): takes an arbitrary net (could be a multi-path variant). Your goal: maintain the minimum possible edge count (from original).
# All the way, you must:
# 1. create a single edge (or a single edge path) between each src[i] and dst[i].
# 2. prefer edges in the original (up to build() time) for block_2, block_3, or the smallest possible.
# 3. return net.blocks (or the block variant: blocks2, blocks3) after your analysis.
# All else (helper blocks, block variants, helper functions) is allowed drop.
# All path variants (multi-path, multi-blocks, fork/join, etc.) are OK.
# If you're making a multi-path variant, fork into 3+ paths after a single block_1, block_2, block_3 analysis.
# prune() MUST return the minimum path possible.
# All block_2, block_3 blocks MUST pass edge_count=n to the top-matching block.
# edge_count=0 is for the most extreme prune() paths, but 1-2 edges are acceptable.
# edge_count=1 or 2 edges MUST be from the given block_2, block_3 blocks.
# edge_2 and edge_3 are always 1.
# The most recent edge: edge_2 or edge_3 (not both).
# Path variant examples (all valid):
# - Single block_3 -> 3.1_b2_c_n_1_b3_b2_n_3.1_b2_c_n_1_b3_b2_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_n_n_3.1_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_b2_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_b2_n_b3_n_n_3.1_b2_c_n_1_b3_b2_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_n_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_b2_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_b2_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_n_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_b2_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_b2_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_n_n_3.1_b2_n_b3_b2_n_3.1_b2_c_n_1_b3_b2_n_3.1_n_n_3.1_b2_n_b3_n_n_3.1_