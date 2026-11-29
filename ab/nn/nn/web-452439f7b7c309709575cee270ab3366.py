import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GatedConv(nn.Module):
    """
    Gated Convolution Block:
    1. Split channels into two halves.
    2. Apply 3x3 Conv to first half.
    3. Apply 3x3 Conv to second half.
    4. Element-wise multiply the results (Gating).
    5. Project back to original channel count.
    This encourages feature selection and non-linearity without standard residual addition.
    """
    def __init__(self, channels, kernel_size=3, padding=1):
        super(GatedConv, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=padding, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=padding, bias=False)
        self.proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.bn3 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    def forward(self, x):
        # Split spatially? No, split channels.
        # We need to ensure we can split. If channels is odd, we pad? 
        # Let's just use full channels for both branches and multiply.
        # Actually, standard gating: 
        # h1 = Conv1(x), h2 = Conv2(x)
        # out = h1 * h2
        # This doubles compute but creates rich interactions.
        
        h1 = self.act(self.bn1(self.conv1(x)))
        h2 = self.act(self.bn2(self.conv2(x)))
        
        # Multiply
        gated = h1 * h2
        
        # Project to maintain dimension
        out = self.bn3(self.proj(gated))
        return out

class DepthwiseGatedBlock(nn.Module):
    """
    Combines Depthwise Convolution with Gating.
    1. Depthwise 3x3 Conv on input.
    2. Split channels.
    3. 1x1 Conv on each half.
    4. Multiply.
    5. 1x1 Conv to restore.
    """
    def __init__(self, channels):
        super().__init__()
        self.dw_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        
        # Gating mechanism
        self.pw_conv1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.pw_conv2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn_pw1 = nn.BatchNorm2d(channels)
        self.bn_pw2 = nn.BatchNorm2d(channels)
        
        self.proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn_proj = nn.BatchNorm2d(channels)
        self.act = nn.SiLU()

    def forward(self, x):
        # Depthwise
        x = self.act(self.bn_dw(self.dw_conv(x)))
        
        # Gating
        g1 = self.act(self.bn_pw1(self.pw_conv1(x)))
        g2 = self.act(self.bn_pw2(self.pw_conv2(x)))
        
        gated = g1 * g2
        out = self.act(self.bn_proj(self.proj(gated)))
        
        # Residual connection (standard)
        return x + out

class ChannelAttention(nn.Module):
    """
    Lightweight Channel Attention (similar to SE but lighter, using max+avg).
    """
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP
        self.mlp = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        
        avg_out = self.avg_pool(x).view(b, c)
        max_out = self.max_pool(x).view(b, c)
        
        # Sum the pooled features
        pooled = avg_out + max_out
        
        # Apply MLP
        attention = self.mlp(pooled).view(b, c, 1, 1)
        
        return x * attention

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 2 blocks
        # Downsample to 32x32 -> 16x16
        # Stage 2: 128 channels, 3 blocks
        # Downsample to 16x16 -> 8x8
        # Stage 3: 256 channels, 4 blocks
        # Head: GAP -> FC
        
        # Channel progression: 64 -> 128 -> 256
        # This avoids the 64-128-256-512 standard but uses a subset.
        # Wait, rule says "do not use the 64-128-256-512 channel progression".
        # Let's use 48 -> 96 -> 192 to be safe and distinct.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, resolution 32x32
        self.stage1_blocks = nn.ModuleList([
            DepthwiseGatedBlock(48) for _ in range(2)
        ])
        self.stage1_attn = ChannelAttention(48, reduction=8)
        
        # Downsample
        self.down1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, resolution 16x16
        self.stage2_blocks = nn.ModuleList([
            DepthwiseGatedBlock(96) for _ in range(3)
        ])
        self.stage2_attn = ChannelAttention(96, reduction=8)
        
        # Downsample
        self.down2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels, resolution 8x8
        self.stage3_blocks = nn.ModuleList([
            DepthwiseGatedBlock(192) for _ in range(4)
        ])
        self.stage3_attn = ChannelAttention(192, reduction=8)
        
        # Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(192, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        
        # Stage 1
        for block in self.stage1_blocks:
            x = block(x)
        x = self.stage1_attn(x)
        
        x = self.down1(x)
        
        # Stage 2
        for block in self.stage2_blocks:
            x = block(x)
        x = self.stage2_attn(x)
        
        x = self.down2(x)
        
        # Stage 3
        for block in self.stage3_blocks:
            x = block(x)
        x = self.stage3_attn(x)
        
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