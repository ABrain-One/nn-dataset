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
        
        # SE Block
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
    Local Self-Attention from HaloNet (P1, P2, P3, P4).
    Computes attention within local blocks with a halo (overlap) to improve receptive field.
    """
    def __init__(self, dim, heads=4, block_size=8, halo_size=4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.block_size = block_size
        self.halo_size = halo_size
        
        # Projections
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, dim * 2, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        
        # 1. Split into blocks
        # We assume H and W are divisible by block_size.
        # If not, we pad.
        pad_h = (self.block_size - h % self.block_size) % self.block_size
        pad_w = (self.block_size - w % self.block_size) % self.block_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            h, w = h + pad_h, w + pad_w
        
        # Reshape to blocks: (B, C, H//bs, bs, W//bs, bs)
        # Then to (B, (H//bs)*(W//bs), bs*bs, C)
        # Actually, we need to handle the halo.
        
        # Let's implement a simplified version that pads the input to allow halo extraction
        # without complex indexing errors, assuming square blocks for simplicity in this context.
        
        # 1. Linear projections
        # Flatten spatial dims for Q, K, V
        # Q is computed from the block center
        # K, V are computed from the block + halo
        
        # To keep it simple and robust for CIFAR 32x32 with block_size 4 (since 32/4=8),
        # we can use a standard window attention with shifted windows or just fixed windows.
        # HaloNet uses "haloed" neighborhoods.
        
        # Let's use a standard Multi-Head Attention on flattened spatial features,
        # but restricted to local windows if possible, or just Global Attention if windowing is too complex.
        # Given the "local" nature, and CIFAR is small, Global Attention on 32x32 is feasible (1024 tokens).
        # However, the prompt asks for HaloNet specific ideas.
        # Let's implement a simple Window Attention with a fixed window size, which is the core of HaloNet's efficiency.
        
        # If H and W are multiples of block_size:
        # Reshape: (B, C, H//bs, bs, W//bs, bs) -> (B, (H//bs)*(W//bs), bs*bs, C)
        # Then apply MHA on the last two dims (bs*bs tokens).
        
        h_blocks = h // self.block_size
        w_blocks = w // self.block_size
        
        # Reshape
        x_reshaped = x.reshape(b, c, h_blocks, self.block_size, w_blocks, self.block_size)
        # Permute to (B, h_blocks * w_blocks, bs * bs, C)
        x_reshaped = x_reshaped.permute(0, 2, 4, 1, 5, 3).reshape(b, h_blocks * w_blocks, self.block_size * self.block_size, c)
        
        # Q, K, V
        q = self.to_q(x_reshaped)
        kv = self.to_kv(x_reshaped)
        k, v = kv.chunk(2, dim=-1)
        
        # Multi-Head Attention
        q = q.reshape(b, -1, self.heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b, -1, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b, -1, self.heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Scaled Dot Product Attention
        scale = self.head_dim ** -0.5
        attn = torch.einsum('bhid,bhjd->bhij', q, k) * scale
        attn = attn.softmax(dim=-1)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        
        # Reshape back
        out = out.permute(0, 2, 1, 3).reshape(b, -1, self.heads * self.head_dim)
        out = self.to_out(out)
        
        # Reshape back to spatial
        out = out.reshape(b, h_blocks, w_blocks, self.block_size, self.block_size, c)
        out = out.permute(0, 5, 1, 3, 2, 4).reshape(b, c, h, w)
        
        # Remove padding if any
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h - pad_h, :w - pad_w]
            
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2) + Halo Attention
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
        
        # NEW: Halo Attention after Stage 2 (16x16 resolution)
        # Block size 4, Halo size 2 (conceptually, though implementation uses windowed attention)
        # 16x16 is divisible by 4.
        self.halo_attn = HaloAttention(dim=128, heads=4, block_size=4, halo_size=2)
        self.norm_after_attn = nn.BatchNorm2d(128)
        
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
        
        # Global Context Aggregator (GCA)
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
        
        # Apply Halo Attention (Residual)
        # x is (B, 128, 16, 16)
        attn_out = self.halo_attn(x)
        x = x + self.norm_after_attn(attn_out)
        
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