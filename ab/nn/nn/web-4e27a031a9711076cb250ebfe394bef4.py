import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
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

class ConvNormAct(nn.Module):
    """Standard Conv -> BatchNorm -> Activation block."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, act=nn.SiLU):
        super(ConvNormAct, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = act(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel-wise attention."""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        mid = max(channels // reduction, 4)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # x: [B, C, H, W]
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = scale.view(x.size(0), -1)
        scale = self.act(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale))
        scale = scale.view(x.size(0), x.size(1), 1, 1)
        return x * scale

class EfficientBlock(nn.Module):
    """
    EfficientNet-style block:
    1. Depthwise Conv
    2. Pointwise Conv (1x1)
    3. SE Block
    4. Residual Connection (with projection if needed)
    """
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=4, drop_path_prob=0.0):
        super(EfficientBlock, self).__init__()
        mid_ch = in_ch * expand_ratio
        
        # Expansion
        self.expand = ConvNormAct(in_ch, mid_ch, kernel_size=1, stride=1, padding=0)
        
        # Depthwise
        self.dw_conv = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False)
        self.bn_dw = nn.BatchNorm2d(mid_ch)
        self.act = nn.SiLU(inplace=True)
        
        # Projection
        self.project = ConvNormAct(mid_ch, out_ch, kernel_size=1, stride=1, padding=0)
        
        # SE
        self.se = SEBlock(out_ch)
        
        # Shortcut
        self.shortcut = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        
        self.drop_path = nn.Identity()
        if drop_path_prob > 0.0:
            self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.expand(x)
        out = self.dw_conv(out)
        out = self.bn_dw(out)
        out = self.act(out)
        out = self.project(out)
        out = self.se(out)
        
        out = identity + out
        out = self.drop_path(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input size if possible, though CIFAR is 32x32.
        # in_shape is typically (C, H, W)
        # We assume standard CIFAR-10 input (3, 32, 32) for spatial calculations if needed,
        # but the network uses AdaptiveAvgPool so it's flexible.
        
        # Architecture:
        # Stem: 3 -> 48 (7x7 conv, stride 2? No, CIFAR is small. Use 3x3 stride 1 to keep spatial dims high initially)
        # Let's use a standard CIFAR-friendly stem: 3 -> 48, 3x3, stride 1.
        
        # Stages:
        # Stage 1: 48 channels, 2 blocks, stride 1 (spatial 32x32)
        # Stage 2: 96 channels, 2 blocks, stride 2 (spatial 16x16)
        # Stage 3: 192 channels, 4 blocks, stride 2 (spatial 8x8)
        # Stage 4: 384 channels, 4 blocks, stride 2 (spatial 4x4)
        
        # Total params estimate:
        # Stem: 3*48*9 = 1296
        # S1: 2 * (48*48*9 + 48*48 + 48*48) approx 2 * (20k + 2k + 2k) = 50k
        # S2: 2 * (96*96*9 + ...) approx 2 * (80k + ...) = 160k
        # S3: 4 * (192*192*9 + ...) approx 4 * (330k + ...) = 1.3M
        # S4: 4 * (384*384*9 + ...) approx 4 * (1.3M + ...) = 5.2M -> Too high.
        
        # Let's reduce depth or width.
        # Target < 5M.
        
        # Revised Plan:
        # Stem: 3 -> 48
        # Stage 1: 48, 2 blocks (stride 1)
        # Stage 2: 96, 2 blocks (stride 2)
        # Stage 3: 192, 3 blocks (stride 2)
        # Stage 4: 384, 3 blocks (stride 2)
        
        # Params:
        # Stem: ~1.3k
        # S1: 2 * (48*48*9 + 48*48 + 48*48) = 2 * (20736 + 2304 + 2304) = ~50k
        # S2: 2 * (96*96*9 + 96*96 + 96*96) = 2 * (82944 + 9216 + 9216) = ~200k
        # S3: 3 * (192*192*9 + 192*192 + 192*192) = 3 * (331776 + 36864 + 36864) = ~1.2M
        # S4: 3 * (384*384*9 + 384*384 + 384*384) = 3 * (1327104 + 147456 + 147456) = ~4.8M
        # Total ~ 6.3M. Still high.
        
        # Reduce S4 to 2 blocks and S3 to 2 blocks.
        # S3: 2 * 400k = 800k
        # S4: 2 * 1.6M = 3.2M
        # Total: 1.3k + 50k + 200k + 800k + 3.2M = 4.25M. Good.
        
        self.stem = ConvNormAct(3, 48, kernel_size=3, stride=1, padding=1)
        
        # Stage 1: 48 ch, 2 blocks
        self.stage1 = nn.Sequential(
            EfficientBlock(48, 48, stride=1, expand_ratio=4, drop_path_prob=0.0),
            EfficientBlock(48, 48, stride=1, expand_ratio=4, drop_path_prob=0.05),
        )
        
        # Stage 2: 96 ch, 2 blocks
        self.stage2 = nn.Sequential(
            EfficientBlock(48, 96, stride=2, expand_ratio=4, drop_path_prob=0.1),
            EfficientBlock(96, 96, stride=1, expand_ratio=4, drop_path_prob=0.15),
        )
        
        # Stage 3: 192 ch, 2 blocks
        self.stage3 = nn.Sequential(
            EfficientBlock(96, 192, stride=2, expand_ratio=4, drop_path_prob=0.2),
            EfficientBlock(192, 192, stride=1, expand_ratio=4, drop_path_prob=0.25),
        )
        
        # Stage 4: 384 ch, 2 blocks
        self.stage4 = nn.Sequential(
            EfficientBlock(192, 384, stride=2, expand_ratio=4, drop_path_prob=0.3),
            EfficientBlock(384, 384, stride=1, expand_ratio=4, drop_path_prob=0.35),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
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