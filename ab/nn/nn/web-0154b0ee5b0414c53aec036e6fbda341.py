import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GatedDWConv(nn.Module):
    """
    Depthwise convolution with a gating mechanism.
    The gate is a 1x1 conv that modulates the DW output.
    """
    def __init__(self, channels, kernel_size=3, padding=1):
        super().__init__()
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding, groups=channels, bias=False)
        self.gate = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        dw_out = self.dw_conv(x)
        gate_out = torch.sigmoid(self.gate(x))
        gated = dw_out * gate_out
        return self.act(self.bn(gated))

class BottleneckBlock(nn.Module):
    """
    A bottleneck block with channel expansion and a global context branch.
    Structure:
    1. Pointwise conv to expand channels (e.g., 1.5x)
    2. Depthwise conv (3x3)
    3. Pointwise conv to project back
    4. Global Context Branch: Global Avg Pool -> Linear -> Sigmoid -> Multiply
    """
    def __init__(self, in_ch, out_ch, expand_ratio=1.5, use_gc=True):
        super().__init__()
        hidden_ch = int(in_ch * expand_ratio)
        
        self.conv1 = nn.Conv2d(in_ch, hidden_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_ch)
        self.act1 = nn.SiLU(inplace=True)
        
        self.conv2 = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, groups=hidden_ch, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_ch)
        self.act2 = nn.SiLU(inplace=True)
        
        self.conv3 = nn.Conv2d(hidden_ch, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        
        self.use_gc = use_gc
        if use_gc:
            self.gc = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(out_ch, out_ch),
                nn.Sigmoid()
            )
        
        # Shortcut
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.act2(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        
        if self.use_gc:
            gc_out = self.gc(out)
            # gc_out shape: (B, out_ch)
            # out shape: (B, out_ch, H, W)
            # Reshape gc_out to (B, out_ch, 1, 1) for broadcasting
            gc_out = gc_out.view(gc_out.size(0), gc_out.size(1), 1, 1)
            out = out * gc_out
        
        return out + identity

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        if len(in_shape) == 3:
            in_channels = in_shape[0]
        elif len(in_shape) == 4:
            in_channels = in_shape[1]
        else:
            in_channels = 3

        # Channel progression: 32 -> 64 -> 128 -> 256
        # Avoids 64-128-256-512. Uses 32-64-128-256.
        
        # Stem: 7x7 conv to capture global context early, then downsample
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels, 16x16
        # 2 BottleneckBlocks with expansion 1.5
        self.stage1 = nn.Sequential(
            BottleneckBlock(32, 32, expand_ratio=1.5, use_gc=False),
            BottleneckBlock(32, 32, expand_ratio=1.5, use_gc=False),
            nn.MaxPool2d(2)
        )
        
        # Stage 2: 64 channels, 8x8
        # 3 BottleneckBlocks with expansion 1.5, GC enabled on last
        self.stage2 = nn.Sequential(
            BottleneckBlock(32, 64, expand_ratio=1.5, use_gc=False),
            BottleneckBlock(64, 64, expand_ratio=1.5, use_gc=False),
            BottleneckBlock(64, 64, expand_ratio=1.5, use_gc=True),
            nn.MaxPool2d(2)
        )
        
        # Stage 3: 128 channels, 4x4
        # 4 BottleneckBlocks with expansion 1.5, GC enabled on last
        self.stage3 = nn.Sequential(
            BottleneckBlock(64, 128, expand_ratio=1.5, use_gc=False),
            BottleneckBlock(128, 128, expand_ratio=1.5, use_gc=False),
            BottleneckBlock(128, 128, expand_ratio=1.5, use_gc=False),
            BottleneckBlock(128, 128, expand_ratio=1.5, use_gc=True)
        )
        
        # Stage 4: 256 channels, 4x4 (no pooling, keep spatial for final)
        # 2 BottleneckBlocks with expansion 1.5, GC enabled
        self.stage4 = nn.Sequential(
            BottleneckBlock(128, 256, expand_ratio=1.5, use_gc=False),
            BottleneckBlock(256, 256, expand_ratio=1.5, use_gc=True)
        )
        
        # Head: Global Average Pooling + Linear
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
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