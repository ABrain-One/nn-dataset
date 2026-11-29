import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple

# --- MANDATORY FOR EVAL ENGINE ---
def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Helper: Stochastic Depth (DropPath) ---
class DropPath(nn.Module):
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

# --- Core Block: "Hyper-Dilated" Residual Block ---
# Inspired by Model 1's Fractal concept (diverse receptive fields) and Model 2's depth.
# Instead of recursive fractals (which can be hard to train from scratch in 1 epoch),
# we use parallel dilated convolutions to capture multi-scale features efficiently.
class HyperDilatedBlock(nn.Module):
    def __init__(self, channels, drop_path_prob=0.0):
        super().__init__()
        self.channels = channels
        
        # Branch 1: Standard 3x3
        self.branch1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        
        # Branch 2: Dilated 3x3 (dilation=2, effective 5x5)
        self.branch2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        
        # Branch 3: Dilated 3x3 (dilation=3, effective 7x7)
        self.branch3 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        
        # Fusion: 1x1 conv to mix the branches
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        identity = x
        
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        
        # Concatenate and fuse
        combined = torch.cat([b1, b2, b3], dim=1)
        out = self.fusion(combined)
        
        out = self.drop_path(out)
        return out + identity

# --- Main Network ---
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        in_channels = in_shape[1] if len(in_shape) == 4 else 3
        
        # Channel progression: 32 -> 64 -> 128 -> 256
        # This is distinct from 64-128-256-512 and 48-96-192-384.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        
        # Stage 1: 32 channels, 32x32 -> 16x16
        # Use HyperDilatedBlocks for multi-scale feature extraction
        self.stage1 = nn.Sequential(
            HyperDilatedBlock(32, drop_path_prob=0.0),
            HyperDilatedBlock(32, drop_path_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        
        # Stage 2: 64 channels, 16x16 -> 8x8
        self.stage2 = nn.Sequential(
            HyperDilatedBlock(64, drop_path_prob=0.0),
            HyperDilatedBlock(64, drop_path_prob=0.0),
            HyperDilatedBlock(64, drop_path_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        
        # Stage 3: 128 channels, 8x8 -> 4x4
        self.stage3 = nn.Sequential(
            HyperDilatedBlock(128, drop_path_prob=0.0),
            HyperDilatedBlock(128, drop_path_prob=0.0),
            HyperDilatedBlock(128, drop_path_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
        )
        
        # Stage 4: 256 channels, 4x4
        # Final stage: Use a simpler block to avoid overfitting on small spatial size
        self.stage4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier with a hidden layer for better feature separation
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, n_classes),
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