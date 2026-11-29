import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GELU(nn.Module):
    def __init__(self):
        super(GELU, self).__init__()
    def forward(self, x):
        return F.gelu(x)

class GatedLinearUnit(nn.Module):
    """
    Gated Linear Unit (GLU) for channel-wise gating.
    Splits channels into two, applies Linear to both, multiplies by sigmoid of one.
    """
    def __init__(self, channels):
        super(GatedLinearUnit, self).__init__()
        self.fc = nn.Linear(channels, channels * 2, bias=False)

    def forward(self, x):
        # x: (B, C)
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=1)
        return x1 * torch.sigmoid(x2)

class ChannelAttention(nn.Module):
    """
    Lightweight channel attention using GELU and GLU.
    """
    def __init__(self, channels, reduction=4):
        super(ChannelAttention, self).__init__()
        mid = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, mid, bias=False)
        self.glu = GatedLinearUnit(mid)
        self.fc2 = nn.Linear(mid, channels, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        b, c, h, w = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = self.fc1(y)
        y = self.act(y)
        y = self.glu(y)
        y = self.fc2(y)
        y = torch.sigmoid(y).view(b, c, 1, 1)
        return x * y

class MBConvBlock(nn.Module):
    """
    MobileNetV3-style block with SE-like attention (using GLU) and optional expansion.
    """
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=1, use_attention=True, reduction=4):
        super(MBConvBlock, self).__init__()
        self.use_attention = use_attention
        self.in_ch = in_ch
        self.out_ch = out_ch
        
        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.GELU(),
                nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_ch)
            )
            if use_attention:
                self.attention = ChannelAttention(out_ch, reduction)
            else:
                self.attention = nn.Identity()
        else:
            expanded = in_ch * expand_ratio
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, expanded, 1, 1, 0, bias=False),
                nn.BatchNorm2d(expanded),
                nn.GELU(),
                nn.Conv2d(expanded, expanded, 3, stride, 1, groups=expanded, bias=False),
                nn.BatchNorm2d(expanded),
                nn.GELU(),
                nn.Conv2d(expanded, out_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_ch)
            )
            if use_attention:
                self.attention = ChannelAttention(out_ch, reduction)
            else:
                self.attention = nn.Identity()

    def forward(self, x):
        out = self.conv(x)
        out = self.attention(out)
        if self.out_ch == self.in_ch:
            return x + out
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32
        # Stage 1: 32 channels, 32x32 (2 MBConv blocks, expand=1)
        # Stage 2: 64 channels, 16x16 (2 MBConv blocks, expand=4, attention)
        # Stage 3: 128 channels, 8x8 (2 MBConv blocks, expand=4, attention)
        # Stage 4: 256 channels, 4x4 (1 MBConv block, expand=4, attention)
        
        # Channel progression: 32, 64, 128, 256 (standard doubling, but unique block structure)
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU()
        )
        
        # Stage 1: 32 channels, 32x32
        self.stage1 = nn.Sequential(
            MBConvBlock(32, 32, stride=1, expand_ratio=1, use_attention=False),
            MBConvBlock(32, 32, stride=1, expand_ratio=1, use_attention=False),
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        
        # Stage 2: 64 channels, 16x16
        self.stage2 = nn.Sequential(
            MBConvBlock(64, 64, stride=1, expand_ratio=4, use_attention=True),
            MBConvBlock(64, 64, stride=1, expand_ratio=4, use_attention=True),
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 3: 128 channels, 8x8
        self.stage3 = nn.Sequential(
            MBConvBlock(128, 128, stride=1, expand_ratio=4, use_attention=True),
            MBConvBlock(128, 128, stride=1, expand_ratio=4, use_attention=True),
        )
        
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 4: 256 channels, 4x4
        self.stage4 = nn.Sequential(
            MBConvBlock(256, 256, stride=1, expand_ratio=4, use_attention=True),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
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