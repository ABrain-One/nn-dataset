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

class NextConvolutionBlock(nn.Module):
    """
    Next Convolution Block (NCB) from Next-ViT (P1).
    Implements the MetaFormer-style block structure:
    1. Norm
    2. Multi-Head Convolutional Attention (MHCA) - group conv as local attention
    3. Residual
    4. Norm
    5. MLP (with expansion ratio 2.0 to save parameters)
    6. Residual
    
    Uses LayerNorm (applied on channel dim after permute) and GELU.
    """
    def __init__(self, channels, num_heads=4, mlp_ratio=2.0):
        super(NextConvolutionBlock, self).__init__()
        self.num_heads = num_heads
        self.channels = channels
        
        # 1. Layer Norm (operates on last dim, so we permute to (B, H, W, C))
        self.norm1 = nn.LayerNorm(channels)
        
        # 2. MHCA: Group convolution acting as local multi-head attention
        # In Next-ViT, MHCA uses group convolutions to compute attention
        # over adjacent tokens (spatial positions) within each head.
        # This captures short-term dependency information efficiently.
        self.mhca = nn.Conv2d(
            channels, 
            channels, 
            kernel_size=3, 
            padding=1, 
            groups=num_heads, 
            bias=False
        )
        
        # 3. Pointwise Conv to mix information across heads
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        
        # 4. Layer Norm
        self.norm2 = nn.LayerNorm(channels)
        
        # 5. MLP with reduced expansion ratio (2.0) to stay within parameter budget
        mlp_dim = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, channels)
        )
        
        # Residual connection
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        # x: (B, C, H, W)
        identity = x
        
        # 1. Norm (apply on channel dim)
        b, c, h, w = x.size()
        x_norm = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x_norm = self.norm1(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        # 2. MHCA (Group Conv) - local attention mechanism
        x_mhca = self.mhca(x_norm)
        
        # 3. Pointwise Conv to restore full channel mixing
        x_mhca = self.pw_conv(x_mhca)
        
        # 4. Residual connection for MHCA
        x = identity + x_mhca
        
        # 5. Norm
        x_norm2 = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x_norm2 = self.norm2(x_norm2)
        x_norm2 = x_norm2.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        # 6. MLP (flatten spatial dims)
        x_mlp = x_norm2.view(b, c, -1).permute(0, 2, 1)  # (B, H*W, C)
        x_mlp = self.mlp(x_mlp)
        x_mlp = x_mlp.permute(0, 2, 1).view(b, c, h, w)
        
        # 7. Residual connection for MLP
        x = x + x_mlp
        
        x = self.drop_path(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 48 (Light stem with GELU)
        # Stage 1: 48 channels, 32x32 (3 Next Convolution Blocks)
        # Stage 2: 96 channels, 16x16 (2 Next Convolution Blocks)
        # Stage 3: 192 channels, 8x8 (2 Next Convolution Blocks)
        # Stage 4: 384 channels, 4x4 (2 Next Convolution Blocks)
        
        # Key Modification: Replaced FractalResBlocks with Next Convolution Blocks (NCB).
        # Rationale: P1 describes the Next Convolution Block as a MetaFormer-style block
        # that uses Multi-Head Convolutional Attention (MHCA) to capture short-term
        # dependency information. This is more efficient than full self-attention and
        # better captures local context than standard convolutions.
        # 
        # Parameter Budget: Using mlp_ratio=2.0 (instead of 4.0) and slightly reduced
        # widths (48/96/192/384) to stay under 5M parameters while maintaining
        # the NCB architecture.
        
        stem_width = 48
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 48 channels, 32x32
        self.stage1 = nn.Sequential(
            NextConvolutionBlock(stem_width, num_heads=4),
            NextConvolutionBlock(stem_width, num_heads=4),
            NextConvolutionBlock(stem_width, num_heads=4),
        )
        
        # Transition 1: 48 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU()
        )
        
        # Stage 2: 96 channels, 16x16
        self.stage2 = nn.Sequential(
            NextConvolutionBlock(96, num_heads=4),
            NextConvolutionBlock(96, num_heads=4),
        )
        
        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU()
        )
        
        # Stage 3: 192 channels, 8x8
        self.stage3 = nn.Sequential(
            NextConvolutionBlock(192, num_heads=4),
            NextConvolutionBlock(192, num_heads=4),
        )
        
        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        
        # Stage 4: 384 channels, 4x4
        self.stage4 = nn.Sequential(
            NextConvolutionBlock(384, num_heads=4),
            NextConvolutionBlock(384, num_heads=4),
        )
        
        # Global Context Aggregator (GCA)
        self.gca = nn.Sequential(
            nn.Linear(384, 96),
            nn.GELU(),
            nn.Linear(96, 384),
            nn.Sigmoid()
        )
        
        # Classifier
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