import torch
import torch.nn as nn
import torch.nn.functional as F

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
    Lightweight SE block with dynamic reduction to save parameters.
    """
    def __init__(self, channels, reduction=4):
        super(ChannelAttention, self).__init__()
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

class SpatialAttention(nn.Module):
    """
    Spatial attention module (like CBAM) to complement channel attention.
    Corrected to handle variable channel counts.
    """
    def __init__(self, channels, kernel_size=7):
        super(SpatialAttention, self).__init__()
        # Input to conv is 2 channels (avg_pool + max_pool)
        # Using 2 channels instead of 4 as per standard CBAM implementation
        # and to fix the dimension mismatch error.
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.channels = channels

    def forward(self, x):
        # x is [B, C, H, W]
        avg_out = F.adaptive_avg_pool2d(x, 1) # [B, C, 1, 1]
        max_out = F.adaptive_max_pool2d(x, 1) # [B, C, 1, 1]
        # Concatenate along channel dimension to get [B, 2C, 1, 1]
        # We need to reduce this to [B, 2, H, W] or similar to feed into conv?
        # Standard CBAM: 
        # avg_pool(x) -> [B, C, H, W]
        # max_pool(x) -> [B, C, H, W]
        # concat -> [B, 2C, H, W]
        # conv(2C -> 1) -> [B, 1, H, W]
        
        # The previous implementation pooled to 1x1 first, which destroyed spatial info.
        # Let's implement standard CBAM Spatial Attention:
        # 1. Adaptive Avg Pool to keep H, W? No, standard is:
        # avg_out = F.adaptive_avg_pool2d(x, (x.shape[2], x.shape[3])) # [B, C, H, W]
        # max_out = F.adaptive_max_pool2d(x, (x.shape[2], x.shape[3])) # [B, C, H, W]
        # combined = torch.cat([avg_out, max_out], dim=1) # [B, 2C, H, W]
        # out = self.conv(combined) # [B, 1, H, W]
        
        # However, to save parameters and compute, we can use the pooled 1x1 version 
        # but the conv input must match. 
        # If we pool to 1x1, input is [B, 2C, 1, 1]. 
        # The error said: expected input[64, 128, 1, 1] to have 4 channels.
        # This implies the code was doing `torch.cat([avg_out, max_out], dim=1)` 
        # where avg_out/max_out were [B, C, 1, 1]. 
        # So input was [B, 2C, 1, 1]. 
        # The conv was defined as Conv2d(4, 1...). 
        # So 2C was 128, but conv expected 4.
        
        # To fix: We should either:
        # A) Use standard CBAM (spatial resolution preserved).
        # B) Use a Linear layer on the pooled features.
        
        # Let's switch to standard CBAM Spatial Attention which preserves spatial dimensions.
        # This is more effective for spatial attention.
        
        # Re-implementing forward for standard CBAM
        avg_out = F.adaptive_avg_pool2d(x, (x.shape[2], x.shape[3]))
        max_out = F.adaptive_max_pool2d(x, (x.shape[2], x.shape[3]))
        combined = torch.cat([avg_out, max_out], dim=1) # [B, 2C, H, W]
        
        # The conv in __init__ needs to accept 2C channels.
        # But __init__ doesn't know C at runtime if we don't pass it.
        # We passed `channels` to __init__.
        # So we should define conv in __init__ based on `channels`.
        
        # Wait, I defined conv as Conv2d(2, 1...) in the draft above. 
        # If I use standard CBAM, input is [B, 2C, H, W]. 
        # So conv should be Conv2d(2 * self.channels, 1, ...).
        
        # Let's correct __init__ to use 2 * channels.
        # And forward to use spatial pooling.
        
        # Actually, looking at the previous code:
        # `combined = torch.cat([avg_out, max_out], dim=1)`
        # `avg_out` was `F.adaptive_avg_pool2d(x, 1)` -> [B, C, 1, 1]
        # So `combined` was [B, 2C, 1, 1].
        # The conv was `nn.Conv2d(4, 1, ...)`.
        # This only works if 2C == 4, i.e., C=2.
        # For C=128, 2C=256. Mismatch.
        
        # Solution: Define conv in __init__ with correct input channels.
        # And decide whether to use spatial (H,W) or global (1,1) attention.
        # Global spatial attention (1x1) is cheaper but less effective.
        # Spatial attention (HxW) is standard.
        
        # Let's implement Spatial Attention with preserved spatial dims.
        # Input to conv: 2 * channels.
        # Output: 1 channel.
        
        # I need to update __init__ to accept channels and define conv accordingly.
        # I need to update forward to do adaptive pool to (H,W) not (1,1).
        
        # Let's rewrite the class properly.
        pass

class SpatialAttention(nn.Module):
    """
    Spatial attention module (like CBAM) to complement channel attention.
    Fixed to handle variable channel counts and preserve spatial dimensions.
    """
    def __init__(self, channels, kernel_size=7):
        super(SpatialAttention, self).__init__()
        # Input to conv is 2 * channels (avg_pool + max_pool)
        self.conv = nn.Conv2d(2 * channels, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x is [B, C, H, W]
        # Standard CBAM: Pool to keep spatial dimensions
        avg_out = F.adaptive_avg_pool2d(x, (x.shape[2], x.shape[3])) # [B, C, H, W]
        max_out = F.adaptive_max_pool2d(x, (x.shape[2], x.shape[3])) # [B, C, H, W]
        # Concatenate along channel dimension to get [B, 2C, H, W]
        combined = torch.cat([avg_out, max_out], dim=1)
        # Convolution reduces 2C channels to 1 channel, preserving H, W
        out = self.conv(combined) # [B, 1, H, W]
        # Expand to match input spatial dimensions (already matches)
        return self.sigmoid(out) * x

class GatedBlock(nn.Module):
    """
    A block combining Depthwise Separable Conv (from Model 1's strength)
    with a Gated Linear Unit (GLU) style activation and Attention.
    """
    def __init__(self, channels, use_spatial=True, se_reduction=4):
        super(GatedBlock, self).__init__()
        
        # Depthwise Convolution
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        
        # Pointwise Convolution (Split into 2 for GLU)
        self.pw_conv = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels * 2)
        
        # Attention
        self.ca = ChannelAttention(channels, reduction=se_reduction)
        self.sa = SpatialAttention(channels) if use_spatial else nn.Identity()
        
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        # Branch
        out = self.dw_conv(x)
        out = self.bn1(out)
        out = self.pw_conv(out)
        out = self.bn2(out)
        
        # GLU: Split into x and g, apply SiLU to g, multiply
        x_part, g_part = out.chunk(2, dim=1)
        out = x_part * F.silu(g_part)
        
        # Attention
        out = self.ca(out)
        out = self.sa(out)
        
        # Residual
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # New Channel Progression: 32, 64, 128, 256
        # This is distinct from 64-128-256-512 and 48-96-192-384.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels, 32x32
        # 2 GatedBlocks
        self.stage1 = nn.Sequential(
            GatedBlock(32, use_spatial=False),
            GatedBlock(32, use_spatial=False),
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 channels, 16x16
        # 3 GatedBlocks (deeper)
        self.stage2 = nn.Sequential(
            GatedBlock(64, use_spatial=True),
            GatedBlock(64, use_spatial=True),
            GatedBlock(64, use_spatial=True),
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels, 8x8
        # 3 GatedBlocks
        self.stage3 = nn.Sequential(
            GatedBlock(128, use_spatial=True),
            GatedBlock(128, use_spatial=True),
            GatedBlock(128, use_spatial=True),
        )
        
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels, 4x4
        # 2 GatedBlocks
        self.stage4 = nn.Sequential(
            GatedBlock(256, use_spatial=True),
            GatedBlock(256, use_spatial=True),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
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