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

class LocalGlobalAttention(nn.Module):
    """
    Dual-Granularity Attention: combines local windowed spatial attention
    with global channel attention. The local spatial context modulates
    the channel attention weights, creating a synergistic effect as
    described in P1: 'the attention mechanism in ATAML has a synergistic
    effect on learning performance.'
    
    Local attention: non-overlapping 2x2 window self-attention.
    Global attention: SE-style channel attention.
    Fusion: local spatial statistics modulate the channel attention MLP.
    """
    def __init__(self, channels, reduction=8):
        super(LocalGlobalAttention, self).__init__()
        mid = max(1, channels // reduction)
        self.mid = mid
        
        # Local windowed attention: operate on 2x2 patches
        self.local_proj = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.local_attn = nn.MultiheadAttention(embed_dim=mid * 4, num_heads=2, batch_first=True)
        
        # Global channel attention (SE-style)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels + mid * 4, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.size()
        
        # Local spatial attention on 2x2 windows
        H2, W2 = H // 2, W // 2
        x_local = self.local_proj(x)  # (B, mid, H, W)
        # Reshape into 2x2 patches using reshape (safe for non-contiguous)
        x_local_patches = x_local.reshape(B, self.mid, H2, 2, W2, 2)
        x_local_patches = x_local_patches.permute(0, 2, 4, 1, 3, 5)  # (B, H2, W2, mid, 2, 2)
        x_local_patches = x_local_patches.reshape(B, H2 * W2, self.mid * 4)
        
        # Self-attention over spatial patches
        x_local_attn, _ = self.local_attn(x_local_patches, x_local_patches, x_local_patches)
        
        # Get spatial statistics from local attention output
        spatial_stats = x_local_attn.mean(dim=1)  # (B, mid*4)
        
        # Global channel attention with spatial modulation
        x_pooled = self.avg_pool(x).view(B, C)  # (B, C)
        # Concatenate channel stats with spatial stats
        combined = torch.cat([x_pooled, spatial_stats], dim=1)  # (B, C + mid*4)
        channel_weights = self.fc(combined).view(B, C, 1, 1)
        
        # Apply combined attention
        out = x * channel_weights
        return out

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Uses Local-Global Attention (LGA) for synergistic spatial + channel attention.
    """
    def __init__(self, channels, depth, use_lga=True):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        if use_lga:
            self.attention = LocalGlobalAttention(channels)
        else:
            # Fallback: simple SE
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            mid = max(1, channels // 8)
            self.fc = nn.Sequential(
                nn.Linear(channels, mid),
                nn.GELU(),
                nn.Linear(mid, channels),
                nn.Sigmoid()
            )
            self.attention = None

    def forward(self, x):
        out = self.branch(x)
        if self.attention is not None:
            out = self.attention(out)
        else:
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
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32 - use simple SE (no LGA at high res to save params)
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3, use_lga=False),
            FractalResBlock(stem_width, depth=3, use_lga=False),
            FractalResBlock(stem_width, depth=3, use_lga=False),
        )
        
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16 - use LGA
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2, use_lga=True),
            FractalResBlock(128, depth=2, use_lga=True),
        )
        
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8 - use LGA
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2, use_lga=True),
            FractalResBlock(256, depth=2, use_lga=True),
        )
        
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        # Stage 4: 512 channels, 4x4 - use LGA
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1, use_lga=True),
            FractalResBlock(512, depth=1, use_lga=True),
        )
        
        # GCA head
        self.gca = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Linear(512, n_classes)
        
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