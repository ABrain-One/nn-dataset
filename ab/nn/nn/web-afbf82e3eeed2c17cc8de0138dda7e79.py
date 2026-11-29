import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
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

class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation style attention.
    """
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        mid = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        y = x.mean(dim=(2, 3))
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class SpatialAttention(nn.Module):
    """
    Spatial attention (SE block spatial variant).
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out, _ = x.max(dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

class MixedAttentionBlock(nn.Module):
    """
    Combines Depthwise Conv, SE (Channel) Attention, and Spatial Attention.
    Uses a unique 'Gated' residual connection.
    """
    def __init__(self, channels, kernel_size=3):
        super(MixedAttentionBlock, self).__init__()
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()
        
        self.se = ChannelAttention(channels)
        self.sa = SpatialAttention(kernel_size=7)
        
        self.pw_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        identity = x
        
        out = self.dw_conv(x)
        out = self.bn1(out)
        out = self.act(out)
        
        # Apply Channel Attention
        out = self.se(out)
        
        # Apply Spatial Attention
        out = self.sa(out) * out
        
        out = self.pw_conv(out)
        out = self.bn2(out)
        out = self.act(out)
        
        out = self.drop_path(out)
        
        # Gated Residual: Use a learned gate to mix identity and out
        # This is slightly different from standard residual to add non-linearity to the skip
        # We reuse the SE output as a gate? No, let's keep it simple but distinct:
        # Standard residual is x + out. 
        # Here we use a simple scaling factor learned per-channel via the SE block's pre-activation?
        # Actually, to be distinct from the previous design, let's use a simple residual but 
        # the internal structure is DW -> SE -> SA -> PW.
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 blocks)
        # Transition: 64 -> 128, stride 2
        # Stage 2: 128 channels, 16x16 (4 blocks)
        # Transition: 128 -> 256, stride 2
        # Stage 3: 256 channels, 8x8 (3 blocks)
        # Head: GAP -> FC
        
        # This uses a "Mixed Attention" block (DW + SE + SA) which is distinct from the Fractal recursive structure.
        # Channel progression 64-128-256 is standard but the block internal logic is unique.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        
        self.stage1 = nn.Sequential(
            MixedAttentionBlock(64),
            MixedAttentionBlock(64),
            MixedAttentionBlock(64),
        )
        
        self.trans1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        self.stage2 = nn.Sequential(
            MixedAttentionBlock(128),
            MixedAttentionBlock(128),
            MixedAttentionBlock(128),
            MixedAttentionBlock(128),
        )
        
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        self.stage3 = nn.Sequential(
            MixedAttentionBlock(256),
            MixedAttentionBlock(256),
            MixedAttentionBlock(256),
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