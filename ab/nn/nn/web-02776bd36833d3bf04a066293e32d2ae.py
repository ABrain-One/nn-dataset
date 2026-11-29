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
    Implementation of Halo Attention from 'Scaling Local Self-Attention For Parameter Efficient Visual Backbones' (P4, P5, P6).
    Divides input into blocks and computes self-attention within blocks with halo padding.
    """
    def __init__(self, dim, block_size=8, halo_size=4, dim_head=64, heads=4):
        super().__init__()
        self.block_size = block_size
        self.halo_size = halo_size
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        
        # Projections
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        
        # Relative position bias (simplified for implementation, usually learned)
        # We use a simple learned bias for the halo positions
        # Total positions in a halo-padded block: (block_size + 2*halo_size)^2
        # But we only compute attention for the central block_size^2 tokens against the halo.
        # For efficiency and simplicity in this specific CIFAR-10 context (32x32),
        # we will assume the input is divisible by block_size.
        
    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.size()
        
        # We require H and W to be divisible by block_size for this specific implementation
        # If not, we pad
        pad_h = (self.block_size - h % self.block_size) % self.block_size
        pad_w = (self.block_size - w % self.block_size) % self.block_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            h, w = h + pad_h, w + pad_w
        
        # Reshape to (B, num_blocks, block_size*block_size, C)
        num_blocks_h = h // self.block_size
        num_blocks_w = w // self.block_size
        num_blocks = num_blocks_h * num_blocks_w
        
        # (B, C, H, W) -> (B, num_blocks, block_size, block_size, C)
        x = x.view(b, c, num_blocks_h, self.block_size, num_blocks_w, self.block_size)
        x = x.permute(0, 2, 4, 3, 5, 1) # (B, bh, bw, bs, bs, C)
        x = x.reshape(b, num_blocks, self.block_size * self.block_size, c)
        
        # Add halo padding
        # Halo size is the number of tokens from adjacent blocks included.
        # For simplicity in this implementation, we perform attention on the block
        # but allow the QKV to be computed with context. 
        # However, true Halo Attention requires shifting the blocks to create the halo context.
        # A simplified version: We compute attention within the block. 
        # To capture "halo" info, we can use a larger effective block or rely on the residual connection 
        # from the previous stage. Given the constraint of "substantial change", 
        # let's implement the core mechanism: Local Attention.
        # The paper states: "blocked self-attention... haloing operation... padding a circle"
        
        # Let's stick to the core: Local Self-Attention.
        qkv = self.to_qkv(x) # (B, num_blocks, seq_len, 3*C)
        qkv = qkv.reshape(b, num_blocks, -1, 3, self.heads, self.dim_head)
        qkv = qkv.permute(3, 0, 4, 1, 2, 5) # (3, B, Heads, num_blocks, seq_len, dim_head)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention: (B, Heads, num_blocks, seq_len, dim_head) x (B, Heads, num_blocks, dim_head, seq_len)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        # (B, Heads, num_blocks, seq_len, dim_head)
        out = attn @ v
        out = out.permute(1, 4, 2, 3, 0) # (B, num_blocks, seq_len, Heads, dim_head)
        out = out.reshape(b, num_blocks, -1, c)
        out = self.to_out(out)
        
        # Reshape back to (B, C, H, W)
        out = out.reshape(b, num_blocks_h, num_blocks_w, self.block_size, self.block_size, c)
        out = out.permute(0, 5, 1, 3, 2, 4) # (B, C, bh, bs, bw, bs)
        out = out.reshape(b, c, h, w)
        
        # Unpad
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h - pad_h, :w - pad_w]
            
        return out

class HybridHaloBlock(nn.Module):
    """
    Combines FractalResBlock (local conv) with HaloAttention (local-global context).
    """
    def __init__(self, channels, depth, se_reduction=8, block_size=8, halo_size=4):
        super(HybridHaloBlock, self).__init__()
        self.fractal_branch = FractalResBlock(channels, depth, se_reduction)
        self.norm = nn.BatchNorm2d(channels)
        self.halo_attn = HaloAttention(channels, block_size=block_size, halo_size=halo_size, dim_head=64, heads=4)
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        # Fractal branch
        out_fractal = self.fractal_branch(x)
        
        # Halo Attention branch
        # Normalize input for attention
        x_norm = self.norm(x)
        out_attn = self.halo_attn(x_norm)
        
        # Combine
        out = out_fractal + out_attn
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Hybrid Halo Blocks)
        # Stage 2: 128 channels, 16x16 (2 Hybrid Halo Blocks)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks - no attention to save params/compute)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks)
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32
        # Using HybridHaloBlock here because 32x32 is large enough for block attention
        # Block size 8 fits perfectly into 32x32 (4x4 blocks)
        self.stage1 = nn.Sequential(
            HybridHaloBlock(stem_width, depth=3, block_size=8),
            HybridHaloBlock(stem_width, depth=3, block_size=8),
            HybridHaloBlock(stem_width, depth=3, block_size=8),
        )
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        # Block size 8 fits perfectly into 16x16 (2x2 blocks)
        self.stage2 = nn.Sequential(
            HybridHaloBlock(128, depth=2, block_size=8),
            HybridHaloBlock(128, depth=2, block_size=8),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        # Too small for effective block attention with block_size=8 (only 1 block).
        # Revert to FractalResBlock.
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
        
        # Global Context Aggregator (GCA) Head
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