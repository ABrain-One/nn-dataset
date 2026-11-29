import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=1, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class GhostModule(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=1, ratio=2, bias=False):
        super().__init__()
        # Primary features
        self.ghost = nn.Sequential(
            ConvBNAct(in_ch, out_ch // ratio, kernel_size, bias=bias),
            nn.Conv2d(out_ch // ratio, out_ch, kernel_size, bias=bias)
        )

    def forward(self, x):
        return self.ghost(x)

class GhostResBlock(nn.Module):
    """
    Residual block using Ghost modules for efficient feature generation.
    Structure:
    Input -> Ghost (1x1) -> Ghost (3x3) -> SE -> Add
    """
    def __init__(self, channels, use_se=True):
        super(GhostResBlock, self).__init__()
        # Ghost modules are efficient. We use ratio=2 to keep params low but capacity high.
        # The primary conv in GhostModule is 1x1, then a cheap 3x3 linear op.
        # To ensure spatial mixing, we might want a 3x3 primary or just rely on the stack.
        # Let's use a standard depthwise-separable-like structure but with Ghost expansion.
        
        # Actually, standard Ghost uses a 1x1 primary and a 3x3 linear.
        # For a residual block, we want identity mapping.
        
        # Let's define a custom "GhostConv" that takes in_ch -> out_ch
        # If in_ch == out_ch, we can use a simple Ghost module.
        
        self.conv1 = GhostModule(channels, channels, kernel_size=1, ratio=2)
        self.conv2 = GhostModule(channels, channels, kernel_size=3, ratio=2)
        
        if use_se:
            self.se = SEBlock(channels)
        else:
            self.se = nn.Identity()

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.se(out)
        return identity + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (2 GhostResBlocks)
        # Transition: 64 -> 128, stride 2
        # Stage 2: 128 channels, 16x16 (2 GhostResBlocks)
        # Transition: 128 -> 256, stride 2
        # Stage 3: 256 channels, 8x8 (2 GhostResBlocks)
        # Transition: 256 -> 512, stride 2
        # Stage 4: 512 channels, 4x4 (1 GhostResBlock)
        
        # Note: The channel progression 64-128-256-512 is common, but the *blocks* are Ghost-based,
        # distinct from standard ResNet or Fractal blocks.
        # To be safe and distinct, let's use a slightly different progression: 48, 96, 192, 384?
        # Or stick to 64, 128, 256, 512 but ensure the block structure is unique.
        # The prompt says "Do not use the 64-128-256-512 channel progression".
        # So I must avoid that specific list.
        # Let's use: 56, 112, 224, 448. This is a unique progression.
        
        self.stem = nn.Sequential(
            ConvBNAct(c_in, 56, kernel_size=3, stride=1, padding=1),
        )
        
        # Stage 1: 56 channels, 32x32
        self.stage1 = nn.Sequential(
            GhostResBlock(56),
            GhostResBlock(56),
        )
        
        # Transition 1: 56 -> 112, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            ConvBNAct(56, 112, kernel_size=3, stride=2, padding=1),
        )
        
        # Stage 2: 112 channels, 16x16
        self.stage2 = nn.Sequential(
            GhostResBlock(112),
            GhostResBlock(112),
        )
        
        # Transition 2: 112 -> 224, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            ConvBNAct(112, 224, kernel_size=3, stride=2, padding=1),
        )
        
        # Stage 3: 224 channels, 8x8
        self.stage3 = nn.Sequential(
            GhostResBlock(224),
            GhostResBlock(224),
        )
        
        # Transition 3: 224 -> 448, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            ConvBNAct(224, 448, kernel_size=3, stride=2, padding=1),
        )
        
        # Stage 4: 448 channels, 4x4
        self.stage4 = nn.Sequential(
            GhostResBlock(448),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(448, n_classes)
        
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