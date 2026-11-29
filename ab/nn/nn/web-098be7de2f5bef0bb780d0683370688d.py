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

class HaloAttention(nn.Module):
    """
    Local self-attention with halo padding (HaloNet style).
    Splits the feature map into non-overlapping blocks, gathers each block
    together with a halo of surrounding pixels (via unfold), computes
    multi-head self-attention within each window, then keeps only the
    centre block tokens and folds back to spatial.
    """
    def __init__(self, dim, block_size=4, halo_size=2, heads=4):
        super().__init__()
        self.block_size = int(block_size)
        self.halo_size = int(halo_size)
        self.heads = int(heads)
        self.dim_head = dim // heads

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.size()
        bs = self.block_size
        hs = self.halo_size

        # Pad spatial so H, W are divisible by block_size
        pad_h = (bs - H % bs) % bs
        pad_w = (bs - W % bs) % bs
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        H_p, W_p = x.shape[2], x.shape[3]
        nH, nW = H_p // bs, W_p // bs

        # Halo: pad the whole map by hs, then unfold (bs+2hs)x(bs+2hs) windows at stride bs
        x_padded = F.pad(x, (hs, hs, hs, hs))  # (B, C, H_p+2hs, W_p+2hs)

        # Unfold windows
        # windows: (B, C*(bs+2hs)^2, nH*nW)
        windows = F.unfold(x_padded, kernel_size=(bs + 2 * hs, bs + 2 * hs), stride=bs)
        window_size = (bs + 2 * hs) ** 2
        windows = windows.reshape(B, C, window_size, nH * nW)
        windows = windows.permute(0, 3, 2, 1)  # (B, nH*nW, window_size, C)
        windows = windows.reshape(B * nH * nW, window_size, C)

        # Multi-head attention on each window
        N, L, D = windows.shape
        qkv = self.qkv(windows)  # (N, L, 3D)
        qkv = qkv.reshape(N, L, 3, self.heads, self.dim_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, N, heads, L, dim_head)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scale = self.dim_head ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        out = attn @ v  # (N, heads, L, dim_head)
        out = out.transpose(1, 2).reshape(N, L, D)
        out = self.proj(out)  # (N, L, D)

        # Keep only the centre bs x bs tokens (crop halo)
        out_2d = out.reshape(N, bs + 2 * hs, bs + 2 * hs, C)
        out_center = out_2d[:, hs:hs + bs, hs:hs + bs, :]  # (N, bs, bs, C)
        out_center = out_center.reshape(N, bs * bs, C)

        # Fold back to spatial
        out_center = out_center.reshape(B, nH, nW, bs, bs, C)
        out_center = out_center.permute(0, 5, 1, 3, 2, 4)  # (B, C, nH, bs, nW, bs)
        out_center = out_center.reshape(B, C, H_p, W_p)

        # Remove padding
        out_center = out_center[:, :, :H, :W]
        return out_center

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

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Uses Halo local self-attention in deep stages, SE in early stages.
    """
    def __init__(self, channels, depth, use_halo=False, spatial_size=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        self.use_halo = use_halo

        if use_halo:
            if spatial_size >= 8:
                self.halo_attn = HaloAttention(channels, block_size=4, halo_size=2, heads=4)
            else:
                self.halo_attn = HaloAttention(channels, block_size=4, halo_size=0, heads=4)
        else:
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Linear(channels, max(1, channels // 8)),
                nn.GELU(),
                nn.Linear(max(1, channels // 8), channels),
                nn.Sigmoid()
            )

    def forward(self, x):
        out = self.branch(x)

        if self.use_halo:
            out = out + self.halo_attn(out)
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

        # Narrower widths (48/96/192/384) keep total params under 5M
        # while preserving the Halo local-attention contribution in deep stages.
        stem_width = 48

        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )

        # Stage 1: 48 channels, 32x32 - SE
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3, use_halo=False, spatial_size=32),
            FractalResBlock(stem_width, depth=3, use_halo=False, spatial_size=32),
            FractalResBlock(stem_width, depth=3, use_halo=False, spatial_size=32),
        )

        # Transition 1: 48 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU()
        )

        # Stage 2: 96 channels, 16x16 - SE
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2, use_halo=False, spatial_size=16),
            FractalResBlock(96, depth=2, use_halo=False, spatial_size=16),
        )

        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU()
        )

        # Stage 3: 192 channels, 8x8 - Halo Attention (block_size=4, halo=2)
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=2, use_halo=True, spatial_size=8),
            FractalResBlock(192, depth=2, use_halo=True, spatial_size=8),
        )

        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )

        # Stage 4: 384 channels, 4x4 - Halo Attention (block_size=4, halo=0)
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1, use_halo=True, spatial_size=4),
            FractalResBlock(384, depth=1, use_halo=True, spatial_size=4),
        )

        # Global Context Aggregator (narrow bottleneck to save params)
        self.gca = nn.Sequential(
            nn.Linear(384, 64),
            nn.GELU(),
            nn.Linear(64, 384),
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