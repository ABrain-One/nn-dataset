import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """
    Stochastic Depth / Drop Path implementation.
    """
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

class GatedSEBlock(nn.Module):
    """
    Squeeze-and-Excitation with Gating (from MobileNetV3 style).
    """
    def __init__(self, channels, reduction=8):
        super(GatedSEBlock, self).__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        b, c, h, w = x.size()
        y = x.mean(dim=(2, 3))
        y = self.act(self.fc1(y))
        y = self.fc2(y)
        y = torch.sigmoid(y).view(b, c, 1, 1)
        return x * y

class GatedBlock(nn.Module):
    """
    MobileNetV3-style block with Gated SE and optional drop path.
    Structure: Conv3x3 (expanded) -> GatedSE -> Conv1x1 (projected) -> BN -> SiLU
    If expand_ratio == 1, the first conv is 1x1 (or identity if no expansion).
    """
    def __init__(self, in_channels, out_channels, expand_ratio=1, drop_prob=0.0):
        super(GatedBlock, self).__init__()
        self.use_residual = (in_channels == out_channels)
        
        hidden = int(in_channels * expand_ratio)
        
        # Expansion conv (1x1)
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True)
        )
        
        # Depthwise conv (3x3)
        self.depthwise = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True)
        )
        
        # Gated SE
        self.se = GatedSEBlock(hidden, reduction=8)
        
        # Projection conv (1x1)
        self.project = nn.Sequential(
            nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        self.drop_path = DropPath(drop_prob)

    def forward(self, x):
        identity = x
        out = self.expand(x)
        out = self.depthwise(out)
        out = self.se(out)
        out = self.project(out)
        out = self.drop_path(out)
        if self.use_residual:
            out = out + identity
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 24
        # Stage 1: 24 channels, 32x32 (2 GatedBlocks, expand 1)
        # Transition: 24 -> 48, 32x32 -> 16x16
        # Stage 2: 48 channels, 16x16 (3 GatedBlocks, expand 2)
        # Transition: 48 -> 96, 16x16 -> 8x8
        # Stage 3: 96 channels, 8x8 (4 GatedBlocks, expand 4)
        # Transition: 96 -> 192, 8x8 -> 4x4
        # Stage 4: 192 channels, 4x4 (2 GatedBlocks, expand 4)
        # Head: Global Pool -> Linear
        
        # Unique channel progression: 24, 48, 96, 192.
        # This avoids the standard 64-128-256-512 progression.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 24 channels, 32x32
        self.stage1 = nn.Sequential(
            GatedBlock(24, 24, expand_ratio=1, drop_prob=0.1),
            GatedBlock(24, 24, expand_ratio=1, drop_prob=0.1),
        )
        
        # Transition 1: 24 -> 48, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 48 channels, 16x16
        self.stage2 = nn.Sequential(
            GatedBlock(48, 48, expand_ratio=2, drop_prob=0.1),
            GatedBlock(48, 48, expand_ratio=2, drop_prob=0.1),
            GatedBlock(48, 48, expand_ratio=2, drop_prob=0.1),
        )
        
        # Transition 2: 48 -> 96, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 96 channels, 8x8
        self.stage3 = nn.Sequential(
            GatedBlock(96, 96, expand_ratio=4, drop_prob=0.1),
            GatedBlock(96, 96, expand_ratio=4, drop_prob=0.1),
            GatedBlock(96, 96, expand_ratio=4, drop_prob=0.1),
            GatedBlock(96, 96, expand_ratio=4, drop_prob=0.1),
        )
        
        # Transition 3: 96 -> 192, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 192 channels, 4x4
        self.stage4 = nn.Sequential(
            GatedBlock(192, 192, expand_ratio=4, drop_prob=0.1),
            GatedBlock(192, 192, expand_ratio=4, drop_prob=0.1),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(192, n_classes)
        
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