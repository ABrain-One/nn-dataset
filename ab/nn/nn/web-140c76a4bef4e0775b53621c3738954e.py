import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        mid = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, mid, bias=False)
        self.fc2 = nn.Linear(mid, channels, bias=False)
        self.act = GELU()

    def forward(self, x):
        # x: [B, C, H, W]
        b, c, h, w = x.size()
        z = F.adaptive_avg_pool2d(x, 1).view(b, c)
        z = self.fc1(z)
        z = self.act(z)
        z = self.fc2(z)
        z = torch.sigmoid(z).view(b, c, 1, 1)
        return x * z

class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super(SpatialAttention, self).__init__()
        # Use a 1x1 convolution to project the concatenated [Avg, Max] features (2*C channels)
        # to a single channel spatial map. This is robust to input spatial dimensions.
        self.conv = nn.Conv2d(2 * channels, 1, kernel_size=1, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, H, W]
        b, c, h, w = x.size()
        avg_out = F.adaptive_avg_pool2d(x, 1)
        max_out = F.adaptive_max_pool2d(x, 1)
        concat = torch.cat([avg_out, max_out], dim=1)
        attn = self.act(self.conv(concat))
        return x * attn

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(channels)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x

class EfficientBlock(nn.Module):
    """
    EfficientNet-style block: Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN -> CBAM
    """
    def __init__(self, in_channels, out_channels, use_residual=True, reduction=16):
        super(EfficientBlock, self).__init__()
        self.use_residual = use_residual and (in_channels == out_channels)
        
        # Depthwise Convolution
        self.dw_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.act1 = GELU()
        
        # Pointwise Convolution (1x1)
        self.pw_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = GELU()
        
        # Attention
        self.attention = CBAM(out_channels, reduction)

    def forward(self, x):
        identity = x
        
        out = self.dw_conv(x)
        out = self.bn1(out)
        out = self.act1(out)
        
        out = self.pw_conv(out)
        out = self.bn2(out)
        out = self.act2(out)
        
        out = self.attention(out)
        
        if self.use_residual:
            out = out + identity
            
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32 (Light stem, GELU)
        # Stage 1: 32 channels, 32x32 (3 EfficientBlocks)
        # Stage 2: 64 channels, 16x16 (4 EfficientBlocks)
        # Stage 3: 128 channels, 8x8 (4 EfficientBlocks)
        # Stage 4: 256 channels, 4x4 (2 EfficientBlocks)
        
        # Channel progression: 32, 64, 128, 256.
        # This is distinct from the 64-128-256-512 progression and the 48-96-192-384 progression.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            GELU()
        )
        
        # Stage 1: 32 channels, 32x32
        self.stage1 = nn.Sequential(
            EfficientBlock(32, 32),
            EfficientBlock(32, 32),
            EfficientBlock(32, 32),
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            GELU()
        )
        
        # Stage 2: 64 channels, 16x16
        self.stage2 = nn.Sequential(
            EfficientBlock(64, 64),
            EfficientBlock(64, 64),
            EfficientBlock(64, 64),
            EfficientBlock(64, 64),
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            GELU()
        )
        
        # Stage 3: 128 channels, 8x8
        self.stage3 = nn.Sequential(
            EfficientBlock(128, 128),
            EfficientBlock(128, 128),
            EfficientBlock(128, 128),
            EfficientBlock(128, 128),
        )
        
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            GELU()
        )
        
        # Stage 4: 256 channels, 4x4
        self.stage4 = nn.Sequential(
            EfficientBlock(256, 256),
            EfficientBlock(256, 256),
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