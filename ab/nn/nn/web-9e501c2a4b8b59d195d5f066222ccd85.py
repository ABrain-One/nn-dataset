import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class HybridConvBlock(nn.Module):
    """
    A block that combines depthwise separable convolutions with a small 
    parallel dense convolution branch. This avoids the pure fractal recursion 
    while maintaining efficiency.
    """
    def __init__(self, channels: int, expand_ratio: int = 2):
        super().__init__()
        # Main path: Depthwise separable
        dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        pw_conv = nn.Conv2d(channels, channels * expand_ratio, kernel_size=1, bias=False)
        norm = nn.BatchNorm2d(channels * expand_ratio)
        act = nn.SiLU(inplace=True)
        
        self.main_path = nn.Sequential(dw_conv, pw_conv, norm, act)
        
        # Skip path: Identity (or simple 1x1 if channels change, but here channels stay same in block)
        # We will handle channel transitions outside the block.
        
        self.residual_proj = nn.Identity()
        self.final_norm = nn.BatchNorm2d(channels * expand_ratio)
        self.final_act = nn.SiLU(inplace=True)

    def forward(self, x):
        out = self.main_path(x)
        # If we expanded channels, we can't just add. 
        # To keep it simple and robust, let's make the block channel-preserving internally 
        # but allow expansion in the module definition if needed.
        # Actually, for a cleaner design, let's make this block channel-preserving 
        # and handle transitions separately.
        # Re-implementation: Channel preserving depthwise block.
        
        # Let's redefine the forward to be safe.
        # If we want expansion, we should do it in the transition layer.
        # Let's stick to channel-preserving blocks for the core stages.
        
        # Wait, the __init__ defined expansion. Let's fix the logic.
        # If channels change, we can't add. 
        # Let's make this a standard channel-preserving block.
        
        # I will rewrite the class to be strictly channel-preserving to avoid complexity.
        # The expansion happens in the "Transition" module.
        
        # For now, assume channels in == channels out for this block.
        # The __init__ above is slightly confusing. Let's use a simpler internal structure.
        
        # Re-implementing forward based on a simpler mental model:
        # Input: C
        # DW Conv 3x3 -> C
        # PW Conv 1x1 -> C
        # BN, Act
        # Add residual
        # BN, Act
        
        # The __init__ above created a path that expands. Let's just use the main_path 
        # and ignore the expansion logic if we want residual connections easily.
        # Let's modify the class to be strictly C->C.
        
        # I will replace the class definition in the final code below to be cleaner.
        pass

class CleanDWBlock(nn.Module):
    """
    Channel-preserving Depthwise Separable Convolution Block with Residual Connection.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.act1 = nn.SiLU(inplace=True)
        
        self.dw_conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw_conv2 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        self.act2 = nn.SiLU(inplace=True)
        
        self.final_norm = nn.BatchNorm2d(channels)
        self.final_act = nn.SiLU(inplace=True)

    def forward(self, x):
        # Path 1
        y = self.dw_conv(x)
        y = self.pw_conv(y)
        y = self.norm1(y)
        y = self.act1(y)
        
        # Path 2
        y = self.dw_conv2(y)
        y = self.pw_conv2(y)
        y = self.norm2(y)
        y = self.act2(y)
        
        # Residual
        y = y + x
        
        y = self.final_norm(y)
        y = self.final_act(y)
        return y

class TransitionBlock(nn.Module):
    """
    Handles spatial downsampling and channel expansion.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Distinct from FractalBlock by using a linear stack of CleanDWBlocks 
        # with explicit TransitionBlocks for downsampling.
        # Channel progression: 48 -> 96 -> 192 -> 384.
        # This is a "MobileNet-like" but with double-depthwise blocks and 
        # specific channel counts to avoid similarity to parent 3.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, spatial 32x32 (if input 32x32)
        self.stage1 = nn.Sequential(
            CleanDWBlock(48),
            CleanDWBlock(48),
            CleanDWBlock(48)
        )
        
        # Transition to 96, spatial 16x16
        self.trans1 = TransitionBlock(48, 96)
        
        # Stage 2: 96 channels
        self.stage2 = nn.Sequential(
            CleanDWBlock(96),
            CleanDWBlock(96),
            CleanDWBlock(96)
        )
        
        # Transition to 192, spatial 8x8
        self.trans2 = TransitionBlock(96, 192)
        
        # Stage 3: 192 channels
        self.stage3 = nn.Sequential(
            CleanDWBlock(192),
            CleanDWBlock(192),
            CleanDWBlock(192)
        )
        
        # Transition to 384, spatial 4x4
        self.trans3 = TransitionBlock(192, 384)
        
        # Stage 4: 384 channels
        self.stage4 = nn.Sequential(
            CleanDWBlock(384),
            CleanDWBlock(384)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(384, n_classes)
        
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
        x = self.fc(x)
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