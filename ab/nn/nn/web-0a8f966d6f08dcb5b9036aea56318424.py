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

        # The "Leaf" processing unit
        # Depthwise separable conv with GELU and BatchNorm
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
    Includes SE (Squeeze-and-Excitation) block for channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # SE Block with GELU
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.branch(x)
        # Apply SE
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = out * y
        
        out = self.drop_path(out)
        return x + out

class HaloAttention(nn.Module):
    """
    Implementation of Local Self-Attention (Halo) from P1/P2/P3/P4.
    Uses neighborhood attention with halo to capture local context efficiently.
    """
    def __init__(self, dim, block_size=4, halo_size=2, heads=4):
        super().__init__()
        self.dim = dim
        self.block_size = block_size
        self.halo_size = halo_size
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        # Projection for Q, K, V
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.size()
        
        # Reshape to (B, H, W, C)
        x = x.permute(0, 2, 3, 1)
        
        # Pad to be divisible by block_size
        pad_h = (self.block_size - h % self.block_size) % self.block_size
        pad_w = (self.block_size - w % self.block_size) % self.block_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_h, 0, pad_w))
        
        h_pad, w_pad = x.shape[1], x.shape[2]
        
        # Split into blocks
        # We want to group pixels into blocks of (block_size x block_size).
        # The number of blocks along H is h_pad // block_size, along W is w_pad // block_size.
        # We reshape to separate the block indices from the intra-block positions.
        
        # Current shape: (B, H_pad, W_pad, C)
        # Reshape to: (B, H_blocks, block_size, W_blocks, block_size, C)
        x = x.reshape(b, h_pad // self.block_size, self.block_size, w_pad // self.block_size, self.block_size, c)
        
        # Permute to group block indices and intra-block positions:
        # (B, H_blocks, W_blocks, block_size, block_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5)
        
        # Flatten the spatial block dimensions and intra-block dimensions:
        # (B, NumBlocks, L, C) where L = block_size * block_size
        num_blocks = (h_pad // self.block_size) * (w_pad // self.block_size)
        l = self.block_size * self.block_size
        x = x.reshape(b, num_blocks, l, c)
        
        # Project Q, K, V
        qkv = self.qkv(x) # (B, N, L, 3*C)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Multi-head
        # (B, N, L, C) -> (B, N, heads, L, head_dim)
        q = q.reshape(b, num_blocks, self.heads, l, self.head_dim)
        k = k.reshape(b, num_blocks, self.heads, l, self.head_dim)
        v = v.reshape(b, num_blocks, self.heads, l, self.head_dim)
        
        # Attention
        # (B, N, heads, L, head_dim)
        # We need to compute attention within each block.
        # q: (B, N, H, L, D)
        # k: (B, N, H, L, D)
        # We transpose k to (B, N, H, D, L) for matrix multiplication
        k_t = k.permute(0, 1, 2, 4, 3)
        
        # (B, N, H, L, L)
        attn = (q @ k_t) * self.scale
        attn = attn.softmax(dim=-1)
        
        # (B, N, H, L, D)
        out = attn @ v
        
        # Combine heads
        # (B, N, L, C)
        out = out.permute(0, 1, 3, 2, 4).reshape(b, num_blocks, l, c)
        
        # Project out
        out = self.proj(out)
        
        # Reshape back to (B, H, W, C)
        # (B, N, L, C) -> (B, H_blocks, W_blocks, block_size, block_size, C)
        out = out.reshape(b, h_pad // self.block_size, w_pad // self.block_size, self.block_size, self.block_size, c)
        
        # Permute back to (B, H_blocks, block_size, W_blocks, block_size, C)
        out = out.permute(0, 1, 3, 2, 4, 5)
        
        # Reshape to (B, H_pad, W_pad, C)
        out = out.reshape(b, h_pad, w_pad, c)
        
        # Remove padding
        if pad_h > 0 or pad_w > 0:
            out = out[:, :h, :w, :]
            
        # Permute back to (B, C, H, W)
        out = out.permute(0, 3, 1, 2)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64 (Light stem with GELU)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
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
        
        # NEW: Halo Attention Block (Local Self-Attention)
        # Inserted after Stage 3 (8x8) to capture mid-level local context
        # which is often lost in purely convolutional fractal structures.
        # Halo size 2, Block size 4. Input 8x8 -> 2x2 blocks of 4x4.
        # This provides a "non-local" (within block) perspective to the CNN.
        self.halo_attn = HaloAttention(dim=256, block_size=4, halo_size=2, heads=4)
        
        # NEW: Global Context Aggregator (GCA)
        self.gca = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Linear(512, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        
        # Apply Halo Attention after Stage 3
        # Residual connection around attention
        x = x + self.halo_attn(x)
        
        x = self.trans3(x)
        x = self.stage4(x)
        
        # Apply Global Context Attention before pooling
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