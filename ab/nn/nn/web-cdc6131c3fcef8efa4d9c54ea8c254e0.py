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
        keep_prob = 1. - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.SiLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class GhostModule(nn.Module):
    """
    Ghost Module: Generates "ghost" features via linear operations to expand channels cheaply.
    """
    def __init__(self, in_channels, out_channels, scale=2):
        super().__init__()
        self.out_channels = out_channels
        self.ghost_channels = out_channels // scale
        self.ghost_channels = max(1, self.ghost_channels)
        self.ghost_channels = (self.ghost_channels // 4) * 4 # Ensure divisibility for depthwise conv
        
        self.ghost_channels = max(4, self.ghost_channels)
        
        # Primary features
        self.ghost_channels = out_channels // scale
        if self.ghost_channels < 4:
            self.ghost_channels = 4
            
        self.ghost_channels = max(4, self.ghost_channels)
        
        # Adjust to ensure total channels match
        self.primary_channels = self.ghost_channels
        self.ghost_channels = out_channels - self.primary_channels
        if self.ghost_channels < 4:
            self.primary_channels = max(4, out_channels - 4)
            self.ghost_channels = out_channels - self.primary_channels
            
        # If we can't split nicely, just use a 1x1 conv for everything
        if self.ghost_channels <= 0:
            self.ghost_channels = 0
            self.primary_channels = out_channels

        self.conv1 = nn.Conv2d(in_channels, self.primary_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.primary_channels)
        self.act = nn.SiLU(inplace=True)
        
        if self.ghost_channels > 0:
            # Depthwise conv for ghost features (cheap linear op)
            self.conv2 = nn.Conv2d(self.primary_channels, self.ghost_channels, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(self.ghost_channels)
        else:
            self.conv2 = nn.Identity()
            self.bn2 = nn.Identity()

    def forward(self, x):
        x1 = self.bn1(self.conv1(x))
        x1 = self.act(x1)
        if self.ghost_channels > 0:
            x2 = self.bn2(self.conv2(x1))
            x2 = self.act(x2)
            return torch.cat([x1, x2], dim=1)
        return x1

class MBConvBlock(nn.Module):
    """
    MobileNetV3-style block: Expand -> Depthwise -> Project -> SE
    """
    def __init__(self, in_channels, out_channels, expand_ratio=4, se_reduction=8, drop_path_prob=0.0):
        super().__init__()
        self.use_residual = (in_channels == out_channels)
        
        mid_channels = int(in_channels * expand_ratio)
        
        # Expand
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True)
        )
        
        # Depthwise
        self.depthwise = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True)
        )
        
        # Project
        self.project = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        # SE
        self.se = SEBlock(out_channels, se_reduction)
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        shortcut = x
        x = self.expand(x)
        x = self.depthwise(x)
        x = self.project(x)
        x = self.se(x)
        x = self.drop_path(x)
        if self.use_residual:
            x = x + shortcut
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32 (Light stem)
        # Stage 1: 32 channels, 32x32 (2 MBConv Blocks, expand 4)
        # Stage 2: 64 channels, 16x16 (3 MBConv Blocks, expand 4)
        # Stage 3: 128 channels, 8x8 (4 MBConv Blocks, expand 4)
        # Stage 4: 256 channels, 4x4 (2 MBConv Blocks, expand 4)
        
        # Channel progression: 32 -> 64 -> 128 -> 256 (Different from 64-128-256-512)
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels, 32x32
        self.stage1 = nn.Sequential(
            MBConvBlock(32, 32, expand_ratio=4, se_reduction=8, drop_path_prob=0.0),
            MBConvBlock(32, 32, expand_ratio=4, se_reduction=8, drop_path_prob=0.0),
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 channels, 16x16
        self.stage2 = nn.Sequential(
            MBConvBlock(64, 64, expand_ratio=4, se_reduction=8, drop_path_prob=0.1),
            MBConvBlock(64, 64, expand_ratio=4, se_reduction=8, drop_path_prob=0.1),
            MBConvBlock(64, 64, expand_ratio=4, se_reduction=8, drop_path_prob=0.1),
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels, 8x8
        self.stage3 = nn.Sequential(
            MBConvBlock(128, 128, expand_ratio=4, se_reduction=8, drop_path_prob=0.2),
            MBConvBlock(128, 128, expand_ratio=4, se_reduction=8, drop_path_prob=0.2),
            MBConvBlock(128, 128, expand_ratio=4, se_reduction=8, drop_path_prob=0.2),
            MBConvBlock(128, 128, expand_ratio=4, se_reduction=8, drop_path_prob=0.2),
        )
        
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels, 4x4
        self.stage4 = nn.Sequential(
            MBConvBlock(256, 256, expand_ratio=4, se_reduction=8, drop_path_prob=0.3),
            MBConvBlock(256, 256, expand_ratio=4, se_reduction=8, drop_path_prob=0.3),
        )
        
        # Ghost Module for final feature expansion before classification
        self.ghost_head = GhostModule(256, 512, scale=2)
        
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
        
        x = self.ghost_head(x)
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