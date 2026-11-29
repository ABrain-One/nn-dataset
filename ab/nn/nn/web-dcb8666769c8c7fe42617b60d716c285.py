import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Building Blocks ---

class GELU(nn.Module):
    """Gaussian Error Linear Unit (PyTorch 1.12+ has F.gelu, but implementing for safety/compat)"""
    def forward(self, x):
        return F.gelu(x)

class SeparableConvBlock(nn.Module):
    """
    Depthwise Separable Convolution Block with GELU.
    Structure:
    Input -> DWConv(3x3) -> BN -> GELU -> PWConv(1x1) -> BN -> GELU
    """
    def __init__(self, in_ch, out_ch, drop_prob=0.0):
        super().__init__()
        self.dw_conv = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = GELU()
        
        self.pw_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = GELU()
        
        self.drop = nn.Dropout2d(drop_prob) if drop_prob > 0 else nn.Identity()

    def forward(self, x):
        x = self.dw_conv(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.pw_conv(x)
        x = self.bn2(x)
        x = self.act2(x)
        x = self.drop(x)
        return x

class DualPathBlock(nn.Module):
    """
    A block that processes input through two parallel branches:
    1. Standard Depthwise-Separable path (3x3)
    2. Dilated Depthwise-Separable path (3x3, dilation=2)
    The outputs are summed (residual connection if channels match, else projection).
    This increases receptive field and feature diversity compared to single-path blocks.
    """
    def __init__(self, in_ch, out_ch, drop_prob=0.0):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        
        # Branch 1: Standard
        self.branch1 = SeparableConvBlock(in_ch, out_ch, drop_prob)
        
        # Branch 2: Dilated
        self.branch2 = SeparableConvBlock(in_ch, out_ch, drop_prob)
        # Modify the dw_conv in branch2 to have dilation=2
        self.branch2.dw_conv = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=2, dilation=2, groups=in_ch, bias=False)

        # Residual projection if channels change
        if in_ch != out_ch:
            self.res_proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.res_proj = nn.Identity()

    def forward(self, x):
        # Process both branches
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        
        # Combine branches
        combined = out1 + out2
        
        # Add residual
        res = self.res_proj(x)
        out = combined + res
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # "Dual-Path Dilated Separable Network"
        # 
        # Distinct from FractalBlock models:
        # 1. Uses parallel dilated paths instead of recursive fractal structures.
        # 2. Uses GELU activation instead of SiLU.
        # 3. Uses a specific channel progression: 32 -> 64 -> 128 -> 256 -> 512.
        #    (Avoids 64-128-256-512 start, starts lower, ends higher).
        # 4. No recursive depth; fixed depth per stage.
        # 
        # Stages:
        # Stem: 3 -> 32 (3x3 Conv)
        # Stage 1: 32 -> 64 (2 DualPathBlocks), Pool
        # Stage 2: 64 -> 128 (3 DualPathBlocks), Pool
        # Stage 3: 128 -> 256 (4 DualPathBlocks), Pool
        # Stage 4: 256 -> 512 (4 DualPathBlocks), GAP
        # 
        # Parameter Count Estimate:
        # Stem: 3*32*9 + 32 = ~860
        # S1 (32->64): 2 blocks.
        #   Block: DW(32,32,9) + PW(32,64) + DW(32,32,9) + PW(32,64) + Proj(32,64)
        #   ~ 32*9*2 + 32*64*2 + 32*64 = 576 + 4096 + 2048 = ~6720 per block. 2 blocks ~13k.
        # S2 (64->128): 3 blocks.
        #   Block: DW(64,64,9) + PW(64,128) ...
        #   ~ 64*9*2 + 64*128*2 + 64*128 = 1152 + 16384 + 8192 = ~25k per block. 3 blocks ~75k.
        # S3 (128->256): 4 blocks.
        #   ~ 128*9*2 + 128*256*2 + 128*256 = 2304 + 65536 + 32768 = ~100k per block. 4 blocks ~400k.
        # S4 (256->512): 4 blocks.
        #   ~ 256*9*2 + 256*512*2 + 256*512 = 4608 + 262144 + 131072 = ~400k per block. 4 blocks ~1.6M.
        # Total ~ 2.1M parameters. Well under 5M.

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            GELU()
        )

        # Stage 1: 32 -> 64
        self.stage1 = nn.Sequential(
            DualPathBlock(32, 64, drop_prob=0.0),
            DualPathBlock(64, 64, drop_prob=0.0),
            nn.AvgPool2d(2)
        )

        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            DualPathBlock(64, 128, drop_prob=0.0),
            DualPathBlock(128, 128, drop_prob=0.0),
            DualPathBlock(128, 128, drop_prob=0.0),
            nn.AvgPool2d(2)
        )

        # Stage 3: 128 -> 256
        self.stage3 = nn.Sequential(
            DualPathBlock(128, 256, drop_prob=0.0),
            DualPathBlock(256, 256, drop_prob=0.0),
            DualPathBlock(256, 256, drop_prob=0.0),
            DualPathBlock(256, 256, drop_prob=0.0),
            nn.AvgPool2d(2)
        )

        # Stage 4: 256 -> 512
        self.stage4 = nn.Sequential(
            DualPathBlock(256, 512, drop_prob=0.0),
            DualPathBlock(512, 512, drop_prob=0.0),
            DualPathBlock(512, 512, drop_prob=0.0),
            DualPathBlock(512, 512, drop_prob=0.0)
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, n_classes)

        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.fc(x)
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