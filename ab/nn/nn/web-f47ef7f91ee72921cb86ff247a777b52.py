import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training:
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class ConvNeXtLeaf(nn.Module):
    """
    ConvNeXt-style inverted bottleneck leaf for the fractal structure.
    Pattern: 1x1 expand (2x) -> GroupNorm -> GELU -> 3x3 depthwise -> GroupNorm -> GELU -> 1x1 project
    Uses GroupNorm (per-channel LayerNorm) instead of BatchNorm, as in ConvNeXt.
    """
    def __init__(self, channels: int, expand_ratio: int = 2):
        super().__init__()
        expanded = channels * expand_ratio
        self.expand = nn.Conv2d(channels, expanded, kernel_size=1, bias=False)
        self.norm1 = nn.GroupNorm(1, expanded)
        self.depthwise = nn.Conv2d(expanded, expanded, kernel_size=3, padding=1, groups=expanded, bias=False)
        self.norm2 = nn.GroupNorm(1, expanded)
        self.project = nn.Conv2d(expanded, channels, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.expand(x)
        x = self.norm1(x)
        x = F.gelu(x)
        x = self.depthwise(x)
        x = self.norm2(x)
        x = F.gelu(x)
        x = self.project(x)
        return x

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block with ConvNeXt-style inverted bottleneck leaves.
    Base case: ConvNeXtLeaf (expand -> GN -> GELU -> DW conv -> GN -> GELU -> project).
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, expand_ratio: int = 2):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        self.leaf = ConvNeXtLeaf(channels, expand_ratio=expand_ratio)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1:
            return self.leaf(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Uses SE (Squeeze-and-Excitation) with GELU for channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8, expand_ratio=2):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, expand_ratio=expand_ratio)
        self.drop_path = DropPath(0.0)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.branch(x)
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = out * y
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10

        # Architecture: ConvNeXt-style inverted bottleneck leaves inside fractal structure.
        # Stem: 3 -> 48 (light stem)
        # Stage 1: 48 ch, 32x32, 3 blocks, depth 3
        # Stage 2: 96 ch, 16x16, 2 blocks, depth 2
        # Stage 3: 192 ch, 8x8, 2 blocks, depth 2
        # Stage 4: 384 ch, 4x4, 2 blocks, depth 1
        # Expand ratio 2 in each leaf (reduced from 6 to fit under 5M params).
        #
        # Key change from previous best (79.91%):
        # - Replaced simple DW-3x3 + BN + GELU + 1x1 leaf with full ConvNeXt inverted
        #   bottleneck: 1x1 expand (2x) -> GN -> GELU -> DW-3x3 -> GN -> GELU -> 1x1 project.
        # - Replaced BatchNorm2d with GroupNorm(1, C) (equivalent to LayerNorm over channels).

        stem_width = 48
        expand_ratio = 2

        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, stem_width),
            nn.GELU()
        )

        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3, expand_ratio=expand_ratio),
            FractalResBlock(stem_width, depth=3, expand_ratio=expand_ratio),
            FractalResBlock(stem_width, depth=3, expand_ratio=expand_ratio),
        )

        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, 96),
            nn.GELU()
        )

        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2, expand_ratio=expand_ratio),
            FractalResBlock(96, depth=2, expand_ratio=expand_ratio),
        )

        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, 192),
            nn.GELU()
        )

        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=2, expand_ratio=expand_ratio),
            FractalResBlock(192, depth=2, expand_ratio=expand_ratio),
        )

        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, 384),
            nn.GELU()
        )

        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1, expand_ratio=expand_ratio),
            FractalResBlock(384, depth=1, expand_ratio=expand_ratio),
        )

        # Global Context Aggregator head (kept from best design)
        self.gca = nn.Sequential(
            nn.Linear(384, 96),
            nn.GELU(),
            nn.Linear(96, 384),
            nn.Sigmoid()
        )

        self.classifier = nn.Linear(384, n_classes)

        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        x = self.trans3(x)
        x = self.stage4(x)

        b, c, h, w = x.size()
        x_pooled = x.mean(dim=[2, 3])
        context = self.gca(x_pooled)
        context = context.view(b, c, 1, 1)
        x = x * context
        x = x.mean(dim=[2, 3])
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        
        # AdamW with momentum mapped to beta1
        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=prm['lr'],
            betas=(prm['momentum'], 0.999),
            weight_decay=1e-4
        )
        
        # Store batch size
        self.batch_size = prm.get('batch', 128)
        
        return self.optimizer

    def learn(self, train_data):
        self.train()
        
        try:
            total_steps = len(train_data)
        except (TypeError, AttributeError):
            total_steps = 1000
        
        # Cosine schedule within 1 epoch
        # Start at lr, end at 0
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=0.0
        )
        
        for i, (inputs, labels) in enumerate(train_data):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            
            self.optimizer.step()
            scheduler.step()