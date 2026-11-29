import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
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

class EfficientBlock(nn.Module):
    """
    EfficientNet-like block:
    Input -> BN -> SiLU -> Depthwise Conv -> BN -> SiLU -> 1x1 Conv -> BN -> (GELU)
    With optional expansion (1x1 Conv before DW) and skip connection.
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0):
        super(EfficientBlock, self).__init__()
        self.use_residual = (stride == 1) and (in_ch == out_ch)
        
        layers = []
        # Expansion
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_ch, in_ch * expand_ratio, 1, bias=False))
            layers.append(nn.BatchNorm2d(in_ch * expand_ratio))
            layers.append(nn.SiLU(inplace=True))
            mid_ch = in_ch * expand_ratio
        else:
            mid_ch = in_ch
            
        # Depthwise
        layers.append(nn.Conv2d(mid_ch, mid_ch, kernel_size, stride, padding=kernel_size//2, groups=mid_ch, bias=False))
        layers.append(nn.BatchNorm2d(mid_ch))
        layers.append(nn.SiLU(inplace=True))
        
        # Projection
        layers.append(nn.Conv2d(mid_ch, out_ch, 1, bias=False))
        layers.append(nn.BatchNorm2d(out_ch))
        
        self.block = nn.Sequential(*layers)
        self.drop_path = DropPath(drop_path_prob)
        
        # Skip connection (identity if shapes match, else 1x1 conv)
        if self.use_residual:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = self.skip(x)
        out = self.block(x)
        out = self.drop_path(out)
        return identity + out

class FractalStem(nn.Module):
    """
    A stem that uses parallel branches with different kernel sizes to capture multi-scale features immediately.
    """
    def __init__(self, in_ch, out_ch):
        super(FractalStem, self).__init__()
        # Branch 1: 3x3
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch // 2),
            nn.SiLU(inplace=True)
        )
        # Branch 2: 1x1
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 2, 1, bias=False),
            nn.BatchNorm2d(out_ch // 2),
            nn.SiLU(inplace=True)
        )
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x = torch.cat([x1, x2], dim=1)
        return self.fusion(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input size
        H, W = in_shape[2], in_shape[3]
        
        # Architecture Design:
        # Stem: FractalStem (3 -> 48)
        # Stage 1: 48 -> 48 (2 EfficientBlocks) -> Downsample to 96
        # Stage 2: 96 -> 96 (2 EfficientBlocks) -> Downsample to 192
        # Stage 3: 192 -> 192 (2 EfficientBlocks) -> Downsample to 384
        # Head: GAP -> FC
        
        # Channel progression: 48, 96, 192, 384 (Non-standard)
        
        self.stem = FractalStem(3, 48)
        
        # Stage 1: 48 channels
        self.stage1 = nn.Sequential(
            EfficientBlock(48, 48, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
            EfficientBlock(48, 48, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
            EfficientBlock(48, 96, kernel_size=3, stride=2, expand_ratio=1, drop_path_prob=0.0), # Downsample
            EfficientBlock(96, 96, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
        )
        
        # Stage 2: 96 channels
        self.stage2 = nn.Sequential(
            EfficientBlock(96, 96, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
            EfficientBlock(96, 96, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
            EfficientBlock(96, 192, kernel_size=3, stride=2, expand_ratio=1, drop_path_prob=0.0), # Downsample
            EfficientBlock(192, 192, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
        )
        
        # Stage 3: 192 channels
        self.stage3 = nn.Sequential(
            EfficientBlock(192, 192, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
            EfficientBlock(192, 192, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
            EfficientBlock(192, 384, kernel_size=3, stride=2, expand_ratio=1, drop_path_prob=0.0), # Downsample
            EfficientBlock(384, 384, kernel_size=3, stride=1, expand_ratio=1, drop_path_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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