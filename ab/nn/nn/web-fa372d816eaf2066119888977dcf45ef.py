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

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM) from P1.
    Combines channel attention (GAP+GMP+MLP+Sigmoid) and spatial attention
    (concat of GAP and GMP -> Conv7x7 -> Sigmoid) in sequential order.
    """
    def __init__(self, channels, reduction=8):
        super(CBAM, self).__init__()
        # Channel Attention
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )
        # Spatial Attention: 7x7 conv on concatenated GAP+GMP (2 channels)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel Attention: use both GAP and GMP
        avg_out = self.channel_mlp(x.mean(dim=[2, 3]))
        max_out = self.channel_mlp(x.amax(dim=[2, 3]))
        channel_weight = (avg_out + max_out).view(x.size(0), x.size(1), 1, 1)
        x = x * channel_weight

        # Spatial Attention
        avg_spatial = x.mean(dim=1, keepdim=True)
        max_spatial = x.amax(dim=1, keepdim=True)
        spatial_map = torch.cat([avg_spatial, max_spatial], dim=1)
        spatial_weight = self.spatial_conv(spatial_map)
        x = x * spatial_weight

        return x

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Uses CBAM (channel + spatial dual-domain attention) instead of SE.
    """
    def __init__(self, channels, depth, cbam_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        self.cbam = CBAM(channels, reduction=cbam_reduction)

    def forward(self, x):
        out = self.branch(x)
        out = self.cbam(out)
        out = self.drop_path(out)
        return x + out

class MultiScaleAttentionHead(nn.Module):
    """
    Multi-Scale Dual-Domain Attention Head from P1/P2.
    Combines: (1) channel attention on GAP features, (2) attention-weighted
    average pooling (AWG). Fuses multiple aggregation pathways.
    """
    def __init__(self, channels, n_classes, reduction=4):
        super(MultiScaleAttentionHead, self).__init__()
        # Channel attention MLP (dual-domain: channel domain)
        self.channel_attention = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )
        # Attention Weighted Average (AWG): learnable spatial attention
        self.awg_proj = nn.Linear(channels, 1, bias=False)
        # Fusion: combine GAP and AWG features
        self.fusion = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Linear(channels, n_classes)
        )

    def forward(self, x):
        b, c, h, w = x.size()
        # Pathway 1: Channel attention on global average pool
        gap = x.mean(dim=[2, 3])  # (B, C)
        ch_weight = self.channel_attention(gap)  # (B, C)
        gap_weighted = gap * ch_weight  # (B, C)

        # Pathway 2: Attention Weighted Average (AWG)
        spatial_scores = self.awg_proj(x.permute(0, 2, 3, 1)).squeeze(-1)  # (B, H, W)
        spatial_weights = F.softmax(spatial_scores.view(b, h * w), dim=1).view(b, h, w)
        awg = (x.permute(0, 2, 3, 1) * spatial_weights.unsqueeze(-1)).mean(dim=[1, 2])  # (B, C)

        # Fuse both pathways
        fused = torch.cat([gap_weighted, awg], dim=1)  # (B, 2C)
        out = self.fusion(fused)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10

        stem_width = 64

        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )

        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )

        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )

        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )

        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )

        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )

        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )

        # Stage 4: 512 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )

        # Multi-Scale Dual-Domain Attention Head
        self.head = MultiScaleAttentionHead(512, n_classes, reduction=4)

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

        x = self.head(x)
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