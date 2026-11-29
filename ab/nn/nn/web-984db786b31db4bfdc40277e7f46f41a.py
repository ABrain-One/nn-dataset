import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth for regularization."""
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

class GELU(nn.Module):
    def __init__(self):
        super(GELU, self).__init__()
    def forward(self, x):
        return F.gelu(x)

class MultiScaleConvBlock(nn.Module):
    """
    A block that processes features at multiple scales simultaneously.
    Uses 1x1, 3x3, and 5x5 convolutions in parallel, then fuses them.
    This captures local, medium, and global-ish context in a single layer.
    """
    def __init__(self, in_ch, out_ch, drop_prob=0.0):
        super(MultiScaleConvBlock, self).__init__()
        
        # Branch 1: 1x1 (fast, pointwise)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            GELU()
        )
        
        # Branch 2: 3x3 (standard local)
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            GELU()
        )
        
        # Branch 3: 5x5 (wider context, depthwise to save params)
        # Depthwise 5x5 followed by 1x1 pointwise
        self.conv5 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=5, padding=2, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            GELU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            GELU()
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(out_ch * 3, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        self.drop_path = DropPath(drop_prob)
        
        # Residual connection projection if channels change
        if in_ch != out_ch:
            self.res_proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.res_proj = nn.Identity()

    def forward(self, x):
        x1 = self.conv1(x)
        x3 = self.conv3(x)
        x5 = self.conv5(x)
        
        # Concatenate and fuse
        fused = torch.cat([x1, x3, x5], dim=1)
        out = self.fusion(fused)
        
        # Residual
        res = self.res_proj(x)
        out = self.drop_path(out) + res
        return out

class ChannelAttention(nn.Module):
    """Simple Squeeze-and-Excite style attention."""
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        mid = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        y = x.view(b, c, h*w).mean(dim=2)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32 (small stem to preserve resolution)
        # Stage 1: 32 channels, 32x32 (2 MultiScale Blocks)
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        # Stage 2: 64 channels, 16x16 (3 MultiScale Blocks)
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        # Stage 3: 128 channels, 8x8 (4 MultiScale Blocks)
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        # Stage 4: 256 channels, 4x4 (2 MultiScale Blocks)
        
        # Channel progression: 32, 64, 128, 256 (different from 64-128-256-512)
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            GELU()
        )
        
        # Stage 1: 32 channels
        self.stage1 = nn.Sequential(
            MultiScaleConvBlock(32, 32, drop_prob=0.0),
            MultiScaleConvBlock(32, 32, drop_prob=0.0),
        )
        
        # Transition 1: 32 -> 64, stride 2
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            GELU()
        )
        
        # Stage 2: 64 channels
        self.stage2 = nn.Sequential(
            MultiScaleConvBlock(64, 64, drop_prob=0.05),
            MultiScaleConvBlock(64, 64, drop_prob=0.05),
            MultiScaleConvBlock(64, 64, drop_prob=0.05),
        )
        
        # Transition 2: 64 -> 128, stride 2
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            GELU()
        )
        
        # Stage 3: 128 channels
        self.stage3 = nn.Sequential(
            MultiScaleConvBlock(128, 128, drop_prob=0.1),
            MultiScaleConvBlock(128, 128, drop_prob=0.1),
            MultiScaleConvBlock(128, 128, drop_prob=0.1),
            MultiScaleConvBlock(128, 128, drop_prob=0.1),
        )
        
        # Transition 3: 128 -> 256, stride 2
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            GELU()
        )
        
        # Stage 4: 256 channels
        self.stage4 = nn.Sequential(
            MultiScaleConvBlock(256, 256, drop_prob=0.15),
            MultiScaleConvBlock(256, 256, drop_prob=0.15),
        )
        
        # Global pooling with attention
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.attention = ChannelAttention(256, reduction=8)
        self.classifier = nn.Linear(256, n_classes)
        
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
        x = self.attention(x)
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