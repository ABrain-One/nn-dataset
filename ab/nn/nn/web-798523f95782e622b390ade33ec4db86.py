import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth (Drop Path)"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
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

class HybridBlock(nn.Module):
    """
    A block that combines:
    1. A standard residual path (Conv 3x3 -> BN -> Act -> Conv 3x3 -> BN)
    2. A "Fractal" path (Depthwise 3x3 -> BN -> Act -> Pointwise 1x1 -> BN)
    The outputs are concatenated and projected back to the original channel dimension.
    This creates a wide, multi-receptive-field feature extractor with efficient parameter usage.
    """
    def __init__(self, channels: int, drop_prob: float = 0.0):
        super().__init__()
        self.channels = channels
        
        # Path 1: Standard Residual (High capacity, local features)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.SiLU(inplace=True)
        
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
        # Path 2: Fractal / Depthwise Separable (Efficient, larger receptive field via recursion or just DW)
        # We use a simple DW + PW here to keep it fast, but structured differently from a standard bottleneck.
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        self.act_dw = nn.SiLU(inplace=True)
        
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)
        
        # Fusion: Concat [ResidualOut, FractalOut] -> 1x1 Conv -> BN
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        self.bn_fuse = nn.BatchNorm2d(channels)
        
        self.drop_path = DropPath(drop_prob)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        # Path 1
        out1 = self.conv1(x)
        out1 = self.bn1(out1)
        out1 = self.act1(out1)
        out1 = self.conv2(out1)
        out1 = self.bn2(out1)
        
        # Path 2
        out2 = self.dw_conv(x)
        out2 = self.bn_dw(out2)
        out2 = self.act_dw(out2)
        out2 = self.pw_conv(out2)
        out2 = self.bn_pw(out2)
        
        # Fuse
        fused = torch.cat([out1, out2], dim=1)
        out = self.fuse(fused)
        out = self.bn_fuse(out)
        
        # Residual connection
        out = identity + out
        out = self.drop_path(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        if len(in_shape) == 3:
            in_channels = in_shape[0]
        elif len(in_shape) == 4:
            in_channels = in_shape[1]
        else:
            in_channels = 3

        # Reduced Channel Progression: 32 -> 64 -> 128 -> 256
        # This keeps the architecture lightweight while maintaining depth.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels, 32x32
        self.stage1 = nn.Sequential(
            HybridBlock(32, drop_prob=0.0),
            # Downsample
            nn.Conv2d(32, 64, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 channels, 16x16
        self.stage2 = nn.Sequential(
            HybridBlock(64, drop_prob=0.0),
            HybridBlock(64, drop_prob=0.0),
            # Downsample
            nn.Conv2d(64, 128, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels, 8x8
        self.stage3 = nn.Sequential(
            HybridBlock(128, drop_prob=0.0),
            HybridBlock(128, drop_prob=0.0),
            # Downsample
            nn.Conv2d(128, 256, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels, 4x4
        # Use a lighter block here to save params
        self.stage4 = nn.Sequential(
            HybridBlock(256, drop_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier with a small hidden layer for better generalization
        # Reduced hidden layer size to save parameters
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, n_classes),
        )
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
        x = self.global_pool(x)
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