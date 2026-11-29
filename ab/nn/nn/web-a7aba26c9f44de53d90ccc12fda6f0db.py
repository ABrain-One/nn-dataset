import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GhostModule(nn.Module):
    """
    Implements GhostNet style ghost generation: cheap linear ops (DWConv + 1x1)
    to generate redundant feature maps, improving efficiency and capacity.
    """
    def __init__(self, in_channels, out_channels, dw_size=3):
        super().__init__()
        self.out_channels = out_channels
        self.ghost_channels = out_channels // 2
        self.ghost_channels = max(1, self.ghost_channels)
        self.primary_channels = out_channels - self.ghost_channels
        
        # Primary branch: standard 1x1 conv
        self.primary = nn.Sequential(
            nn.Conv2d(in_channels, self.primary_channels, 1, bias=False),
            nn.BatchNorm2d(self.primary_channels),
            nn.SiLU(inplace=True)
        )
        
        # Ghost branch: DWConv -> 1x1
        self.ghost = nn.Sequential(
            nn.Conv2d(self.primary_channels, self.primary_channels, dw_size, padding=dw_size//2, groups=self.primary_channels, bias=False),
            nn.BatchNorm2d(self.primary_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.primary_channels, self.ghost_channels, 1, bias=False),
            nn.BatchNorm2d(self.ghost_channels)
        )

    def forward(self, x):
        x1 = self.primary(x)
        x2 = self.ghost(x1)
        return torch.cat([x1, x2], dim=1)

class EfficientSE(nn.Module):
    """
    Squeeze-and-Excitation with a small bottleneck to reduce parameters.
    """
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
        return x * y.expand_as(x)

class DualPathBlock(nn.Module):
    """
    A block that combines a Ghost module and a standard depthwise-separable path,
    with SE attention. This differs from FractalBlock by using explicit parallel
    paths with different receptive fields and attention, rather than recursive
    fractal splitting.
    """
    def __init__(self, in_channels, out_channels, use_se=True, dw_size=3):
        super().__init__()
        self.use_se = use_se
        
        # Path 1: Ghost module (efficient expansion)
        self.path1 = GhostModule(in_channels, out_channels, dw_size=dw_size)
        
        # Path 2: Depthwise separable with larger kernel for wider context
        self.path2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, dw_size + 2, padding=(dw_size + 2)//2, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        
        # Fusion: 1x1 conv to mix the two paths
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        
        if self.use_se:
            self.se = EfficientSE(out_channels)

    def forward(self, x):
        x1 = self.path1(x)
        x2 = self.path2(x)
        # Concatenate and fuse
        x_cat = torch.cat([x1, x2], dim=1)
        out = self.fusion(x_cat)
        if self.use_se:
            out = self.se(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10

        # Architecture Design:
        # Stem: 3 -> 32
        # Stage 1: 32 -> 64 (2x DualPathBlock) -> AvgPool -> 64
        # Stage 2: 64 -> 128 (3x DualPathBlock) -> AvgPool -> 128
        # Stage 3: 128 -> 256 (3x DualPathBlock) -> AvgPool -> 256
        # Stage 4: 256 -> 512 (2x DualPathBlock)
        # Head: GAP -> FC
        
        # Channel progression: 32, 64, 128, 256, 512
        # This avoids the 64-128-256-512 standard ResNet progression by starting lower
        # and using a different block structure (DualPath with Ghost + SE).
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64
        self.stage1 = nn.Sequential(
            DualPathBlock(32, 64, use_se=False),
            DualPathBlock(64, 64, use_se=True)
        )
        self.pool1 = nn.AvgPool2d(2)
        
        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            DualPathBlock(64, 128, use_se=False),
            DualPathBlock(128, 128, use_se=True),
            DualPathBlock(128, 128, use_se=True)
        )
        self.pool2 = nn.AvgPool2d(2)
        
        # Stage 3: 128 -> 256
        self.stage3 = nn.Sequential(
            DualPathBlock(128, 256, use_se=False),
            DualPathBlock(256, 256, use_se=True),
            DualPathBlock(256, 256, use_se=True)
        )
        self.pool3 = nn.AvgPool2d(2)
        
        # Stage 4: 256 -> 512
        self.stage4 = nn.Sequential(
            DualPathBlock(256, 512, use_se=False),
            DualPathBlock(512, 512, use_se=True)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier with a small bottleneck
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, n_classes)
        )
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.pool1(x)
        
        x = self.stage2(x)
        x = self.pool2(x)
        
        x = self.stage3(x)
        x = self.pool3(x)
        
        x = self.stage4(x)
        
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