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

class HaloLocalAttention(nn.Module):
    """
    Implements Halo-Local Self-Attention as described in P6 (HaloNet).
    Splits feature map into non-overlapping blocks, pads each with a 'halo' 
    (pixels from neighboring blocks) to extend receptive field, then applies 
    self-attention within each padded block.
    Input: (B, C, H, W)
    """
    def __init__(self, dim, num_heads=4, block_size=4, halo_size=1):
        super(HaloLocalAttention, self).__init__()
        self.num_heads = num_heads
        self.block_size = block_size
        self.halo_size = halo_size
        self.scale = (dim // num_heads) ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        
        # The effective sequence length for attention is (block_size + 2*halo_size)^2
        # But we only keep the center (block_size)^2 for output
        self.block_len = (block_size + 2 * halo_size) ** 2
        self.center_len = block_size ** 2
        self.dim_head = dim // num_heads

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        # Ensure H and W are divisible by block_size
        # For CIFAR-10 32x32 -> Stage 3 is 8x8. 8 is divisible by 4.
        
        # 1. Split into blocks
        nh = H // self.block_size
        nw = W // self.block_size
        
        # 2. Haloing: Pad original image with halo_size, then extract patches
        x_padded = F.pad(x, (self.halo_size, self.halo_size, self.halo_size, self.halo_size), mode='constant', value=0)
        
        S = self.block_size + 2 * self.halo_size
        
        # Extract patches using unfold for efficiency
        # unfold expects (N, C, H, W) and returns (N, C * S * S, num_blocks)
        # step = block_size
        patches = F.unfold(x_padded, kernel_size=S, stride=self.block_size)
        # patches: (B, C * S * S, num_blocks)
        num_blocks = nh * nw
        # Reshape to (B, num_blocks, C, S*S)
        # Use reshape instead of view to handle non-contiguous tensors safely
        patches = patches.reshape(B, C, S * S, num_blocks)
        patches = patches.permute(0, 3, 2, 1) # (B, num_blocks, S*S, C)
        
        # 3. Compute Q, K, V
        qkv = self.qkv(patches) # (B, num_blocks, L, 3*C)
        # Reshape to separate heads
        # (B, num_blocks, L, 3 * heads * dim_head)
        qkv = qkv.reshape(B, num_blocks, self.block_len, 3, self.num_heads, self.dim_head)
        qkv = qkv.permute(3, 0, 4, 1, 2, 5) # (3, B, heads, L, dim_head)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 4. Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        out = attn @ v # (B, heads, L, dim_head)
        out = out.transpose(1, 2) # (B, L, heads, dim_head)
        # Merge heads: (B, L, heads * dim_head) = (B, L, C)
        out = out.reshape(B, num_blocks, self.block_len, C)
        
        # 5. Project
        out = self.proj(out) # (B, num_blocks, L, C)
        
        # 6. Crop back to center (block_size x block_size)
        # The center of the S x S patch is the original block.
        # We need to extract the center (block_size x block_size) from the (S x S) grid.
        # Reshape out to (B, num_blocks, C, S, S)
        # Note: out is (B, num_blocks, L, C) where L = S*S
        # We permute to (B, num_blocks, C, L) then reshape to (B, num_blocks, C, S, S)
        out = out.permute(0, 1, 3, 2) # (B, num_blocks, C, L)
        out = out.reshape(B, num_blocks, C, S, S)
        
        crop_start = self.halo_size
        crop_end = self.halo_size + self.block_size
        out_cropped = out[:, :, :, crop_start:crop_end, crop_start:crop_end]
        
        # 7. Reassemble
        # out_cropped: (B, num_blocks, C, block_size, block_size)
        # We want to map back to (B, C, H, W)
        # H = nh * block_size, W = nw * block_size
        # num_blocks = nh * nw
        # We need to reshape (B, nh*nw, C, bs, bs) to (B, C, nh, bs, nw, bs) then to (B, C, H, W)
        out_cropped = out_cropped.reshape(B, nh, nw, C, self.block_size, self.block_size)
        out_cropped = out_cropped.permute(0, 3, 1, 4, 2, 5) # (B, C, nh, bs, nw, bs)
        out_cropped = out_cropped.reshape(B, C, H, W)
        
        return out_cropped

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
        
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # NEW: Halo Local Attention Block at Stage 3 (8x8)
        self.halo_attn = HaloLocalAttention(dim=256, num_heads=4, block_size=4, halo_size=1)
        self.norm_halo = nn.LayerNorm(256)
        
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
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
        
        # Apply Halo Local Attention
        B, C, H, W = x.size()
        # LayerNorm on the sequence dimension (flattened spatial)
        x_seq = x.flatten(2).transpose(1, 2) # (B, H*W, C)
        x_seq = self.norm_halo(x_seq)
        x_ln = x_seq.transpose(1, 2).reshape(B, C, H, W)
        
        x = x + self.halo_attn(x_ln)
        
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