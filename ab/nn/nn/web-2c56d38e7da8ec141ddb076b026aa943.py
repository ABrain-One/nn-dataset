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

class LocalAttention(nn.Module):
    """
    Lightweight Local Self-Attention (HaloNet style).
    Splits the feature map into non-overlapping blocks and applies multi-head attention within each block.
    """
    def __init__(self, channels, block_size=4, heads=2, dim_head=16):
        super().__init__()
        self.channels = channels
        self.block_size = block_size
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = heads * dim_head
        
        # Projections: 1x1 Convs to map C -> inner_dim
        self.to_q = nn.Conv2d(channels, self.inner_dim, 1, bias=False)
        self.to_k = nn.Conv2d(channels, self.inner_dim, 1, bias=False)
        self.to_v = nn.Conv2d(channels, self.inner_dim, 1, bias=False)
        
        # Output projection: 1x1 Conv to map inner_dim -> C
        self.to_out = nn.Conv2d(self.inner_dim, channels, 1, bias=False)
        
        # Scale
        self.scale = dim_head ** -0.5

    def forward(self, x):
        b, c, h, w = x.shape
        
        # Check if dimensions are divisible by block_size
        if h % self.block_size != 0 or w % self.block_size != 0:
            # Fallback: If not divisible, we could pad, but for our fixed sizes (32,16,8,4) with bs=4, it works.
            # If it doesn't work, we just do global attention on the flattened map? 
            # For robustness, let's just ensure we handle the reshape correctly.
            # In our architecture, H,W are always multiples of 4.
            pass
            
        # 1. Apply projections on the original (B, C, H, W) tensor
        q_full = self.to_q(x) # (B, inner_dim, H, W)
        k_full = self.to_k(x)
        v_full = self.to_v(x)
        
        # 2. Reshape spatial dims to separate blocks
        # Input: (B, inner_dim, H, W)
        # We want to treat each (block_size x block_size) patch as a sequence of tokens.
        
        # Reshape H and W into (num_blocks, block_size)
        # (B, inner_dim, H/bs, bs, W/bs, bs)
        q = q_full.reshape(b, self.inner_dim, h // self.block_size, self.block_size, w // self.block_size, self.block_size)
        k = k_full.reshape(b, self.inner_dim, h // self.block_size, self.block_size, w // self.block_size, self.block_size)
        v = v_full.reshape(b, self.inner_dim, h // self.block_size, self.block_size, w // self.block_size, self.block_size)
        
        # 3. Permute to group block tokens together
        # We want shape: (B, num_blocks, inner_dim, block_tokens)
        # Current: (B, inner_dim, H_blocks, bs, W_blocks, bs)
        # Permute to: (B, H_blocks, W_blocks, inner_dim, bs, bs)
        q = q.permute(0, 2, 4, 1, 3, 5)
        k = k.permute(0, 2, 4, 1, 3, 5)
        v = v.permute(0, 2, 4, 1, 3, 5)
        
        # Flatten block tokens and spatial block positions into a single "batch" of sequences
        # (B, H_blocks * W_blocks, inner_dim, block_tokens)
        num_blocks = (h // self.block_size) * (w // self.block_size)
        block_tokens = self.block_size * self.block_size
        q = q.reshape(b, num_blocks, self.inner_dim, block_tokens)
        k = k.reshape(b, num_blocks, self.inner_dim, block_tokens)
        v = v.reshape(b, num_blocks, self.inner_dim, block_tokens)
        
        # 4. Multi-head Attention
        # Split inner_dim into heads
        # (B, num_blocks, heads, dim_head, block_tokens)
        q = q.reshape(b, num_blocks, self.heads, self.dim_head, block_tokens)
        k = k.reshape(b, num_blocks, self.heads, self.dim_head, block_tokens)
        v = v.reshape(b, num_blocks, self.heads, self.dim_head, block_tokens)
        
        # Transpose to (B, num_blocks, heads, block_tokens, dim_head) for matmul
        q = q.permute(0, 1, 2, 4, 3)
        k = k.permute(0, 1, 2, 4, 3)
        v = v.permute(0, 1, 2, 4, 3)
        
        # Attention dots: (B, num_blocks, heads, block_tokens, dim_head) @ (B, num_blocks, heads, dim_head, block_tokens)
        # Result: (B, num_blocks, heads, block_tokens, block_tokens)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = dots.softmax(dim=-1)
        
        # Combine with V: (B, num_blocks, heads, block_tokens, block_tokens) @ (B, num_blocks, heads, block_tokens, dim_head)
        # Result: (B, num_blocks, heads, block_tokens, dim_head)
        out = torch.matmul(attn, v)
        
        # 5. Merge heads and project out
        # (B, num_blocks, heads, block_tokens, dim_head) -> (B, num_blocks, heads * dim_head, block_tokens)
        # Which is (B, num_blocks, inner_dim, block_tokens)
        out = out.permute(0, 1, 2, 4, 3).reshape(b, num_blocks, self.inner_dim, block_tokens)
        
        # 6. Reshape back to spatial dimensions
        # (B, num_blocks, inner_dim, block_tokens) -> (B, H_blocks, W_blocks, inner_dim, bs, bs)
        # We need to split num_blocks back into H_blocks and W_blocks
        h_blocks = h // self.block_size
        w_blocks = w // self.block_size
        
        out = out.reshape(b, h_blocks, w_blocks, self.inner_dim, self.block_size, self.block_size)
        
        # Permute to (B, inner_dim, H_blocks, bs, W_blocks, bs)
        out = out.permute(0, 3, 1, 4, 2, 5)
        
        # Reshape to (B, inner_dim, H, W)
        out = out.reshape(b, self.inner_dim, h, w)
        
        # Apply output projection (1x1 conv)
        out = self.to_out(out)
        
        return out

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Local Attention -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, block_size=4):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Local Attention replaces Depthwise Conv
        self.attn = LocalAttention(channels, block_size=block_size, heads=2, dim_head=16)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, block_size)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, block_size)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, block_size)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            # Apply Attention, BN, Act, PW Conv, BN
            out = self.attn(x)
            out = self.bn1(out)
            out = self.act(out)
            out = self.conv_pw(out)
            out = self.bn2(out)
            return out
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes SE (Squeeze-and-Excitation) block for channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8, block_size=4):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, block_size)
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Replaced Depthwise Conv in FractalBlock leaves with Local Attention.
        # Rationale: P2/P3 state that self-attention provides "content-dependent interactions" 
        # and "parameter-independent scaling of receptive fields". This allows the network 
        # to adaptively mix features based on content, which is superior to static conv filters 
        # for complex CIFAR-10 classes.
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32
        # Block size 4 is suitable for 32x32 (8x8 blocks)
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3, block_size=4),
            FractalResBlock(stem_width, depth=3, block_size=4),
            FractalResBlock(stem_width, depth=3, block_size=4),
        )
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        # Block size 4 is suitable for 16x16 (4x4 blocks)
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2, block_size=4),
            FractalResBlock(128, depth=2, block_size=4),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        # Block size 4 is suitable for 8x8 (2x2 blocks)
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2, block_size=4),
            FractalResBlock(256, depth=2, block_size=4),
        )
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        # Stage 4: 512 channels, 4x4
        # Block size 4 is suitable for 4x4 (1x1 block, effectively global attention on 4x4)
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1, block_size=4),
            FractalResBlock(512, depth=1, block_size=4),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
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
        
        x = self.global_pool(x)
        x = x.flatten(1)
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