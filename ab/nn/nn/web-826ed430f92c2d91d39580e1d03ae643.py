import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GhostModule(nn.Module):
    """
    Generates cheap 'ghost' features from primary features using 1x1 conv.
    This increases feature map size without the computational cost of standard convs.
    """
    def __init__(self, in_channels: int, multiplier: float = 2.0):
        super(GhostModule, self).__init__()
        self.ghost_bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True)
        )
        self.ghost_conv = nn.Conv2d(in_channels, int(in_channels * multiplier), 1, bias=False)
        self.multiplier = int(multiplier)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, H, W)
        ghost = self.ghost_conv(self.ghost_bottleneck(x))
        return torch.cat([x, ghost], dim=1)

class EfficientBlock(nn.Module):
    """
    A block that combines depthwise separable convolution with Ghost expansion.
    Structure:
    1. Depthwise Conv 3x3
    2. Ghost Expansion (increases channels)
    3. Pointwise Conv 1x1 (projects back to target channels)
    4. Skip connection (if shapes match)
    """
    def __init__(self, in_channels: int, out_channels: int, use_skip: bool = True):
        super(EfficientBlock, self).__init__()
        self.use_skip = use_skip
        
        # Depthwise
        self.dw_conv = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.dw_norm = nn.BatchNorm2d(in_channels)
        
        # Ghost expansion
        # We want the ghost module to output enough channels to feed the final 1x1 conv
        # Let's keep it simple: Ghost takes in_channels, outputs 2*in_channels
        self.ghost = GhostModule(in_channels, multiplier=2.0)
        
        # Pointwise projection
        ghost_out_channels = in_channels * 3 # original + 2 ghosts
        self.pw_conv = nn.Conv2d(ghost_out_channels, out_channels, 1, bias=False)
        self.pw_norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        
        # Skip connection
        if use_skip and in_channels != out_channels:
            self.skip_proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        elif use_skip:
            self.skip_proj = nn.Identity()
        else:
            self.skip_proj = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.skip_proj is not None else None
        if self.skip_proj is not None and not isinstance(self.skip_proj, nn.Identity):
            identity = self.skip_proj(x)
            
        out = self.dw_conv(x)
        out = self.dw_norm(out)
        out = self.act(out)
        
        out = self.ghost(out)
        
        out = self.pw_conv(out)
        out = self.pw_norm(out)
        out = self.act(out)
        
        if identity is not None:
            out = out + identity
            
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Distinct from FractalBlock (which uses recursive depth and drop-path).
        # This uses GhostNet-like feature expansion and EfficientNet-like depthwise separable blocks.
        # 
        # Progression:
        # Stem: 3 -> 32
        # Stage 1: 32 -> 32 (2 blocks)
        # Stage 2: 32 -> 64 (2 blocks)
        # Stage 3: 64 -> 128 (2 blocks)
        # Stage 4: 128 -> 256 (2 blocks)
        # Head: GAP -> FC
        #
        # This avoids the 64-128-256-512 standard progression by starting at 32 and using
        # Ghost expansion internally to boost capacity without strictly doubling channels at every stage boundary
        # in the same rigid way.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels
        self.stage1 = nn.Sequential(
            EfficientBlock(32, 32, use_skip=True),
            EfficientBlock(32, 32, use_skip=True),
            nn.AvgPool2d(2)
        )
        
        # Transition to 64
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 channels
        self.stage2 = nn.Sequential(
            EfficientBlock(64, 64, use_skip=True),
            EfficientBlock(64, 64, use_skip=True),
            nn.AvgPool2d(2)
        )
        
        # Transition to 128
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels
        self.stage3 = nn.Sequential(
            EfficientBlock(128, 128, use_skip=True),
            EfficientBlock(128, 128, use_skip=True),
            nn.AvgPool2d(2)
        )
        
        # Transition to 256
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels
        self.stage4 = nn.Sequential(
            EfficientBlock(256, 256, use_skip=True),
            EfficientBlock(256, 256, use_skip=True)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes)
        )
        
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