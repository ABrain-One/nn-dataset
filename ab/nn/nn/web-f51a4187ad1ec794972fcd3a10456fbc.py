import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Building Blocks ---

class DropPath(nn.Module):
    """Stochastic Depth (Drop Path)"""
    def __init__(self, drop_prob=0.):
        super().__init__()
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

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block from Model 1.
    Structure:
    If depth == 1: DWConv(3x3) -> PWConv(1x1) -> BN -> SiLU
    If depth > 1:
        Left = FractalBlock(depth-1)
        Right = FractalBlock(depth-1) -> FractalBlock(depth-1)
        Join = Mean of [Left, Right] (with optional drop path)
    """
    def __init__(self, depth: int, channels: int, drop_prob: float = 0.0):
        super().__init__()
        self.depth = int(depth)
        channels = int(channels)

        # Base Block
        self.base_block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        if self.depth > 1:
            self.left = FractalBlock(self.depth - 1, channels, drop_prob)
            self.right_1 = FractalBlock(self.depth - 1, channels, drop_prob)
            self.right_2 = FractalBlock(self.depth - 1, channels, drop_prob)
            self.drop_path = DropPath(drop_prob)
        else:
            self.left = None
            self.right_1 = None
            self.right_2 = None
            self.drop_path = nn.Identity()

    def forward(self, x):
        if self.depth == 1:
            return self.base_block(x)
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        
        # Combine
        combined = (out_left + out_right) / 2.0
        return self.drop_path(combined)

class MultiScaleFractalStage(nn.Module):
    """
    Stage that combines a Fractal Block (deep, narrow) with a Standard Residual Block (shallow, wide).
    This creates a 'Wide-Fractal' architecture.
    
    Structure:
    1. Residual Block: Standard Conv 3x3 -> BN -> SiLU -> Conv 3x3 -> BN -> Add Residual
    2. Fractal Block: Recursive Fractal (depth 2)
    3. Fuse: Average of Residual Output and Fractal Output
    4. Downsample: AvgPool2d(2)
    """
    def __init__(self, in_ch, out_ch, drop_prob=0.0):
        super().__init__()
        
        # Residual Path (Standard)
        # If channels change, we need a projection for the skip connection
        self.res_conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.res_bn1 = nn.BatchNorm2d(out_ch)
        self.res_act1 = nn.SiLU(inplace=True)
        
        self.res_conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.res_bn2 = nn.BatchNorm2d(out_ch)
        self.res_act2 = nn.SiLU(inplace=True)
        
        if in_ch != out_ch:
            self.res_proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.res_proj = nn.Identity()

        # Fractal Path (Deep)
        # We apply the Fractal Block on the input (in_ch) and project to out_ch? 
        # Or keep channels same? 
        # Let's keep channels same for the Fractal path to save params, then project.
        # Actually, FractalBlock requires same in/out channels.
        # So: Input (in_ch) -> FractalBlock(depth=2, in_ch) -> Project(in_ch -> out_ch)
        self.frac_block = FractalBlock(2, in_ch, drop_prob)
        self.frac_proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )

        # Fusion
        self.fuse_act = nn.SiLU(inplace=True)

        # Downsampling
        self.pool = nn.AvgPool2d(2)

    def forward(self, x):
        # Residual Path
        res_out = self.res_conv1(x)
        res_out = self.res_bn1(res_out)
        res_out = self.res_act1(res_out)
        res_out = self.res_conv2(res_out)
        res_out = self.res_bn2(res_out)
        res_out = self.res_act2(res_out)
        
        res_skip = self.res_proj(x)
        res_out = res_out + res_skip

        # Fractal Path
        frac_out = self.frac_block(x)
        frac_out = self.frac_proj(frac_out)

        # Fuse
        fused = (res_out + frac_out) / 2.0
        fused = self.fuse_act(fused)
        
        # Downsample
        fused = self.pool(fused)
        
        return fused

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 48
        # Stage 1: 48 -> 96 (MultiScaleFractalStage)
        # Stage 2: 96 -> 192 (MultiScaleFractalStage)
        # Stage 3: 192 -> 384 (MultiScaleFractalStage)
        # Head: GAP -> FC
        
        # This design uses:
        # 1. FractalBlocks (from Model 1) for depth and feature reuse.
        # 2. Standard Residual Blocks (from Model 3/4 concepts) for stability.
        # 3. Parallel fusion of these two paths.
        # 4. Unique channel progression 48-96-192-384.
        # 5. SiLU activation.
        # 6. AdamW training (fixed).
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        self.stage1 = MultiScaleFractalStage(48, 96, drop_prob=0.0)
        
        # Stage 2: 96 -> 192
        self.stage2 = MultiScaleFractalStage(96, 192, drop_prob=0.0)
        
        # Stage 3: 192 -> 384
        self.stage3 = MultiScaleFractalStage(192, 384, drop_prob=0.0)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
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