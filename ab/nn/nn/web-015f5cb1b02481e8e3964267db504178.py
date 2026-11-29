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
    Uses GELU in the SE gating mechanism for smoother channel re-weighting.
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

class MHCA(nn.Module):
    """
    Multi-Head Convolutional Attention (MHCA) from Next-ViT (P3, P4).
    Replaces standard MHSA with a deployment-friendly convolutional attention.
    It captures local dependencies efficiently while maintaining the ability
    to model long-range dependencies through the combination of depthwise
    and pointwise convolutions in a multi-head manner.
    """
    def __init__(self, dim, heads=8, qkv_bias=True, proj_bias=True):
        super(MHCA, self).__init__()
        assert dim % heads == 0, "dim must be divisible by num_heads"
        self.heads = heads
        self.head_dim = dim // heads
        
        # Q, K, V projections
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        
        # Depthwise convolution for local spatial mixing
        # Kernel size 3x3 is standard for local attention
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        
        # Projection
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # x: (B, N, C)
        B, N, C = x.shape
        H, W = int(N ** 0.5), int(N ** 0.5)
        
        # Reshape to spatial dims for depthwise conv
        x_spatial = x.permute(0, 2, 1).reshape(B, C, H, W)
        
        # Apply depthwise conv to capture local spatial info
        x_spatial = self.dw_conv(x_spatial)
        x = x_spatial.reshape(B, C, N).permute(0, 2, 1)
        
        # Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot product attention
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        out = attn @ v
        
        # Merge heads
        out = out.transpose(1, 2).reshape(B, N, C)
        
        # Projection
        out = self.proj(out)
        return out

class NextTransformerBlock(nn.Module):
    """
    Next Transformer Block (NTB) inspired by Next-ViT (P3, P4).
    Uses MHCA instead of standard MHSA for efficiency and better convergence.
    Structure: Norm -> MHCA -> Residual -> Norm -> FFN -> Residual
    """
    def __init__(self, dim, mlp_ratio=4.0, heads=8):
        super(NextTransformerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MHCA(dim, heads=heads)
        self.drop_path = DropPath(0.0) # No stochastic depth for 1-epoch stability
        
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.GELU(),
        )

    def forward(self, x):
        # x: (B, N, C)
        residual = x
        x = self.norm1(x)
        x = self.attn(x)
        x = self.drop_path(x)
        x = residual + x
        
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = self.drop_path(x)
        x = residual + x
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # 
        # NEW: Next-ViT Hybrid Head
        # Instead of just pooling Stage 4 (4x4) features, we flatten the Stage 3 (8x8)
        # features (64 tokens) and process them with a single Next Transformer Block (NTB)
        # using Multi-Head Convolutional Attention (MHCA).
        # This captures global context more effectively than simple pooling on 4x4 features
        # while remaining efficient. The 8x8 resolution provides enough spatial detail for
        # attention to be meaningful but small enough to be fast.
        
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
        # We use the output of Stage 3 for the transformer head.
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # Next-ViT Head:
        # Flatten 8x8 features (64 tokens) of 256 channels.
        # Process with a Next Transformer Block.
        # Then pool and classify.
        
        self.head_norm = nn.LayerNorm(256)
        self.head_block = NextTransformerBlock(dim=256, mlp_ratio=4.0, heads=8)
        
        # Classifier
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        
        # x is now (B, 256, 8, 8)
        B, C, H, W = x.size()
        
        # Flatten to sequence of tokens
        # (B, C, H, W) -> (B, H*W, C)
        x_tokens = x.flatten(2).transpose(1, 2)
        
        # Normalize before transformer
        x_tokens = self.head_norm(x_tokens)
        
        # Pass through Next Transformer Block
        x_tokens = self.head_block(x_tokens)
        
        # Global Average Pooling over tokens
        x_pooled = x_tokens.mean(dim=1)
        
        # Classification
        logits = self.classifier(x_pooled)
        
        return logits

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