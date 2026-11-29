import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ChannelAttention(nn.Module):
    """
    SE-style attention that modulates channels.
    """
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        mid = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)
        self.act = nn.SiLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (N, C, H, W)
        b, c, h, w = x.shape
        z = x.mean(dim=(2, 3))  # (N, C)
        z = self.act(self.fc1(z))
        z = self.fc2(z)
        z = self.sigmoid(z).view(b, c, 1, 1)
        return x * z

class SpatialAttention(nn.Module):
    """
    Spatial attention: avg + max pool -> 1x1 conv -> sigmoid
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = x.mean(dim=1, keepdim=True)
        max_pool = x.max(dim=1, keepdim=True)[0]
        combined = torch.cat([avg_pool, max_pool], dim=1)
        s = self.sigmoid(self.conv(combined))
        return x * s

class EfficientBlock(nn.Module):
    """
    Depthwise Separable Conv Block with SE + Spatial Attention and Residual Connection.
    Structure: DW Conv -> BN -> Act -> PW Conv -> BN -> Attention -> Act -> Residual
    """
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=1, use_attention=True):
        super(EfficientBlock, self).__init__()
        mid_ch = in_ch * expand_ratio
        
        # Projection if channels change
        self.proj = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
            
        # Main path: Depthwise
        self.dw_conv = nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.act = nn.SiLU(inplace=True)
        
        # Pointwise
        self.pw_conv = nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        
        # Attention
        self.attention = nn.Identity()
        if use_attention:
            self.attention = nn.Sequential(
                ChannelAttention(out_ch),
                SpatialAttention()
            )
            
    def forward(self, x):
        identity = self.proj(x)
        
        out = self.dw_conv(x)
        out = self.bn1(out)
        out = self.act(out)
        
        out = self.pw_conv(out)
        out = self.bn2(out)
        
        out = self.attention(out)
        out = self.act(out)
        
        return out + identity

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        in_ch = in_shape[0] if len(in_shape) == 3 else 3
        
        # Architecture:
        # Stem: 3 -> 32
        # Stage 1: 32 -> 64 (x2)
        # Stage 2: 64 -> 128 (x2)
        # Stage 3: 128 -> 256 (x2)
        # Head: GAP -> FC
        
        # Channel progression: 32, 64, 128, 256 (Avoids 64-128-256-512)
        # Uses EfficientNet-like blocks with SE + Spatial Attention
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64
        self.stage1 = nn.Sequential(
            EfficientBlock(32, 32, stride=1, expand_ratio=1, use_attention=False),
            EfficientBlock(32, 32, stride=1, expand_ratio=1, use_attention=False),
            EfficientBlock(32, 64, stride=2, expand_ratio=1, use_attention=True),
            EfficientBlock(64, 64, stride=1, expand_ratio=1, use_attention=True),
        )
        
        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            EfficientBlock(64, 64, stride=1, expand_ratio=1, use_attention=False),
            EfficientBlock(64, 64, stride=1, expand_ratio=1, use_attention=False),
            EfficientBlock(64, 128, stride=2, expand_ratio=1, use_attention=True),
            EfficientBlock(128, 128, stride=1, expand_ratio=1, use_attention=True),
        )
        
        # Stage 3: 128 -> 256
        self.stage3 = nn.Sequential(
            EfficientBlock(128, 128, stride=1, expand_ratio=1, use_attention=False),
            EfficientBlock(128, 128, stride=1, expand_ratio=1, use_attention=False),
            EfficientBlock(128, 256, stride=2, expand_ratio=1, use_attention=True),
            EfficientBlock(256, 256, stride=1, expand_ratio=1, use_attention=True),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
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