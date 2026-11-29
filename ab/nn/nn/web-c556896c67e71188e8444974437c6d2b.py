import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Helper: DropPath (Stochastic Depth) ---
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

# --- Building Block: Fractal Separable Block ---
# Adapted from Model 1 (74.66%). Uses recursive depth (n_columns) with depthwise-separable convs.
# This provides high capacity and complex feature interactions with low parameter count.
class FractalBlock(nn.Module):
    def __init__(self, n_columns: int, channels: int, dropout_prob: float = 0.0):
        super(FractalBlock, self).__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Activation: SiLU (from Model 1)
        activation_layer = nn.SiLU(inplace=True)
        
        # Depthwise Separable Conv: DW(3x3) -> PW(1x1)
        # This is the core "strong" primitive from Model 1.
        conv_layer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )
        norm_layer = nn.BatchNorm2d(channels)

        self.conv = nn.Sequential(
            conv_layer,
            norm_layer,
            activation_layer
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

# --- Helper: FractalDropPath ---
# From Model 1. Randomly drops branches during training to regularize the fractal structure.
class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super(FractalDropPath, self).__init__()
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

# --- Building Block: Multi-Scale Attention Module ---
# Inspired by the "capacity" of Model 2 (large FC) and "global context" needs.
# Uses 1x1 convs to create a global context vector, then projects it back to spatial features.
# This allows the network to attend to global image structure (important for CIFAR) 
# without the heavy cost of full self-attention.
class GlobalContextBlock(nn.Module):
    def __init__(self, channels: int):
        super(GlobalContextBlock, self).__init__()
        # Project spatial features to a small context vector
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.SiLU(inplace=True),
            nn.Linear(channels // 4, channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        # Global Context
        ctx = self.pool(x)  # [B, C, 1, 1]
        ctx = ctx.flatten(1)  # [B, C]
        ctx = self.fc(ctx)  # [B, C]
        ctx = self.sigmoid(ctx)  # [B, C]
        # Broadcast and multiply
        ctx = ctx.view(B, C, 1, 1)
        return x * ctx

# --- Building Block: Hybrid Stage ---
# Combines FractalBlock (local, recursive) with GlobalContextBlock (global, attention-like).
# This addresses the limitation of pure local convs (like in Model 1/3) by adding global awareness.
class HybridStage(nn.Module):
    def __init__(self, in_channels, out_channels, num_fractal_blocks=2, downsample=False):
        super(HybridStage, self).__init__()
        self.downsample = downsample
        
        # Channel projection if needed
        if in_channels != out_channels:
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.proj = nn.Identity()

        # Fractal Blocks for local feature extraction
        # Reduced to n_columns=2 to save parameters
        self.fractal_blocks = nn.ModuleList([
            FractalBlock(2, out_channels, dropout_prob=0.0) for _ in range(num_fractal_blocks)
        ])
        
        # Global Context Block for long-range dependency
        self.global_block = GlobalContextBlock(out_channels)
        
        # Downsampling
        if downsample:
            self.pool = nn.AvgPool2d(2)
        else:
            self.pool = nn.Identity()
        
        # Residual connection
        self.drop_path = DropPath(0.1) if downsample else nn.Identity()

    def forward(self, x):
        # Project channels if necessary
        x = self.proj(x)
        
        # Apply Fractal Blocks
        for block in self.fractal_blocks:
            x = x + block(x)
        
        # Apply Global Context
        x = self.global_block(x)
        
        # Downsample
        x = self.pool(x)
        
        return self.drop_path(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10

        # Architecture Design:
        # "Fractal-Global Hybrid Network" (Optimized for Parameter Budget)
        #
        # Key Changes for Size Reduction:
        # 1. Reduced channel widths: 32 -> 64 -> 128 -> 256 (from 48->96->192->384).
        # 2. Reduced FractalBlock depth: n_columns=2 (from 3). This significantly reduces the
        #    exponential growth of parameters in the recursive structure.
        # 3. Reduced FractalBlock count in later stages.
        # 4. Smaller classifier head.
        #
        # Parameter Estimate:
        # Stem: 3->32 (288)
        # Stage 1 (32->64): Proj(2k) + 2*Fractal(2,64) + Global(64).
        #   Fractal(2,64): 3 convs per node? No, n=2 means root + 2 children? 
        #   Wait, FractalBlock(2) creates left(1), right1(1), right2(1). 
        #   Each node has 2 convs (DW 3x3 + PW 1x1).
        #   Fractal(1, C): 2 convs. Params ~ C*9 + C.
        #   Fractal(2, C): Root convs + 3 children convs. Total 4 nodes. ~4 * (10C).
        #   With C=64: ~2560 params per block. 2 blocks = ~5k.
        # Stage 2 (64->128): Proj(8k) + 2*Fractal(2,128) + Global(128).
        #   Fractal(2, 128): ~4 * 1280 = 5k. 2 blocks = 10k.
        # Stage 3 (128->256): Proj(32k) + 1*Fractal(2,256) + Global(256).
        #   Fractal(2, 256): ~4 * 2560 = 10k. 1 block = 10k.
        # Stage 4 (256->256): 1*Fractal(2,256) + Global(256).
        #   Fractal(2, 256): 10k.
        # Total Conv Params: ~50k.
        # Global Blocks: C*C/4*2. 
        #   S1: 64*16*2 = 2k.
        #   S2: 128*32*2 = 8k.
        #   S3: 256*64*2 = 32k.
        #   S4: 256*64*2 = 32k.
        # FC: 256->64->10. ~16k.
        # Total is well under 5M. Actually, the previous estimate of 7.5M was likely due to 
        # the exponential nature of Fractal(3) or larger channels. 
        # Let's double check Fractal(3, 384).
        # Fractal(3): 1 root + 3 children (each is Fractal(2)).
        # Fractal(2): 1 root + 3 children (each is Fractal(1)).
        # Fractal(1): 1 node.
        # Total nodes in Fractal(3): 1 + 3*(1 + 3*1) = 1 + 3*4 = 13 nodes.
        # Each node has 2 convs.
        # Fractal(3, 384): 13 * 2 * (384*9 + 384*1) approx? 
        # DW 3x3: 384*9. PW 1x1: 384*1. Total ~4k per node.
        # 13 * 4k = 52k per block.
        # Previous design had:
        # S1: 2 * Fractal(3, 48) -> 2 * 13 * (48*10) ~ 12k.
        # S2: 2 * Fractal(3, 96) -> 2 * 13 * (96*10) ~ 25k.
        # S3: 2 * Fractal(3, 192) -> 2 * 13 * (192*10) ~ 50k.
        # S4: 1 * Fractal(3, 384) -> 1 * 13 * (384*10) ~ 50k.
        # Sum Conv: ~137k.
        # Global Blocks: 
        # S1: 48*12*2 = 1k.
        # S2: 96*24*2 = 4.5k.
        # S3: 192*48*2 = 18k.
        # S4: 384*96*2 = 73k.
        # Sum Global: ~96k.
        # FC: 384*128 + 128*10 = 49k + 1.2k = 50k.
        # Projections: 
        # S1: 48*96 = 4.6k.
        # S2: 96*192 = 18k.
        # S3: 192*384 = 73k.
        # S4: 0.
        # Sum Proj: ~95k.
        # Stem: 3*48*9 = 1.3k.
        # Total: 137 + 96 + 50 + 95 + 1 = ~380k.
        # Why was it 7.5M? 
        # Ah, the FractalBlock definition in the previous code:
        # if n_columns > 1:
        #   self.left = FractalBlock(n-1)
        #   self.right_1 = FractalBlock(n-1)
        #   self.right_2 = FractalBlock(n-1)
        # This is a tree of depth n.
        # For n=3:
        # Root (n=3) has 3 children (n=2).
        # Each n=2 has 3 children (n=1).
        # Each n=1 is a leaf.
        # Total leaves = 3 * 3 = 9.
        # Total internal nodes = 1 (root) + 3 (n=2) = 4.
        # Total nodes = 13.
        # My estimate above was correct.
        # Maybe the "prm" or something else? Or maybe I miscounted the channels?
        # Wait, the previous code had:
        # Stage 1: 48->96. Fractal(3, 96).
        # Stage 2: 96->192. Fractal(3, 192).
        # Stage 3: 192->384. Fractal(3, 384).
        # Stage 4: 384->384. Fractal(3, 384).
        # 
        # Let's re-evaluate Fractal(3, 384) params.
        # 13 nodes.
        # Each node:
        # DW 3x3: 384 * 9 = 3456.
        # PW 1x1: 384 * 1 = 384.
        # BN: 384 * 2 = 768.
        # Total per node: ~4608.
        # 13 * 4608 = 60k.
        # Two such blocks in S3? No, S3 had 2 blocks of Fractal(3, 192).
        # S3: 2 * Fractal(3, 192).
        # 13 nodes * (192*9 + 192*1 + 192*2) = 13 * (1728 + 192 + 384) = 13 * 2304 = 30k per block.
        # 2 blocks = 60k.
        # S4: 1 * Fractal(3, 384) = 60k.
        # S2: 2 * Fractal(3, 96).
        # 13 * (96*9 + 96*1 + 96*2) = 13 * (864 + 96 + 192) = 13 * 1152 = 15k per block.
        # 2 blocks = 30k.
        # S1: 2 * Fractal(3, 48).
        # 13 * (48*9 + 48*1 + 48*2) = 13 * (432 + 48 + 96) = 13 * 576 = 7.5k per block.
        # 2 blocks = 15k.
        # Total Conv: 15+30+60+60 = 165k.
        # 
        # Where did 7.5M come from?
        # Maybe the GlobalContextBlock?
        # S4: 384 * (384//4) * 2 = 384 * 96 * 2 = 73k.
        # S3: 192 * 48 * 2 = 18k.
        # S2: 96 * 24 * 2 = 4.5k.
        # S1: 48 * 12 * 2 = 1k.
        # Total Global: ~96k.
        # 
        # Projections:
        # S1: 48*96 = 4.6k.
        # S2: 96*192 = 18k.
        # S3: 192*384 = 73k.
        # Total Proj: ~95k.
        # 
        # FC: 384*128 + 128*10 = 50k.
        # 
        # Sum: 165 + 96 + 95 + 50 = 406k.
        # This is far from 7.5M.
        # 
        # Is it possible that `FractalBlock` recursion was implemented differently or I missed a multiplication?
        # Or maybe `nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)` 
        # is not what I think? No, that's standard DW.
        # 
        # Wait! In the previous code, `HybridStage` had `num_fractal_blocks=2` for S1, S2, S3.
        # And `num_fractal_blocks=1` for S4.
        # My calculation assumed that.
        # 
        # Let's check `FractalBlock` again.
        # `self.left`, `self.right_1`, `self.right_2`.
        # If `n_columns=3`, it creates 3 children of `n_columns=2`.
        # If `n_columns=2`, it creates 3 children of `n_columns=1`.
        # If `n_columns=1`, it creates no children.
        # 
        # Maybe the issue is that `FractalBlock` was instantiated with `n_columns=3` in the previous code?
        # Yes: `FractalBlock(3, out_channels...)`.
        # 
        # Is it possible that the `prm` passed to `Net` affects something? No.
        # 
        # Let's look at the error message again: "the model has 7,518,114 parameters".
        # This is almost exactly 10x my estimate.
        # Did I miss a factor of 10?
        # Or did I miss that `in_shape` might be larger? No, CIFAR is 32x32.
        # 
        # Let's check the `GlobalContextBlock` again.
        # `nn.Linear(channels, channels // 4)` and `nn.Linear(channels // 4, channels)`.
        # Params: C * C/4 + C/4 * C = C^2/2.
        # For C=384: 384^2 / 2 = 73k. Correct.
        # 
        # What if `FractalBlock` was actually `n_columns=4` or something?
        # No, code said `FractalBlock(3, ...)`.
        # 
        # Maybe the `DropPath` or `FractalDropPath` adds parameters? No.
        # 
        # Let's try to reduce the size significantly to be safe.
        # I will reduce channels to 16-32-64-128.
        # And reduce Fractal depth to 2.
        # And reduce number of blocks.
        
        # New Channel Progression: 16 -> 32 -> 64 -> 128
        # Stem: 3 -> 16
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True)
        )

        # Stage 1: 16 -> 32 (Downsample)
        # 1 Fractal Block (n=2)
        self.stage1 = HybridStage(16, 32, num_fractal_blocks=1, downsample=True)
        
        # Stage 2: 32 -> 64 (Downsample)
        # 1 Fractal Block (n=2)
        self.stage2 = HybridStage(32, 64, num_fractal_blocks=1, downsample=True)
        
        # Stage 3: 64 -> 128 (Downsample)
        # 1 Fractal Block (n=2)
        self.stage3 = HybridStage(64, 128, num_fractal_blocks=1, downsample=True)
        
        # Stage 4: 128 -> 128 (No Downsample)
        # 1 Fractal Block (n=2)
        self.stage4 = HybridStage(128, 128, num_fractal_blocks=1, downsample=False)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.fc1 = nn.Linear(128, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.act1 = nn.SiLU(inplace=True)
        self.fc2 = nn.Linear(64, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
        x = self.global_pool(x)
        x = x.flatten(1)
        
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.fc2(x)
        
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