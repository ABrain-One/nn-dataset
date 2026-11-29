import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x)
        y = y.view(b, c)
        y = self.excitation(y)
        y = y.view(b, c, 1, 1)
        return x * y

class EfficientBlock(nn.Module):
    """
    EfficientNet-style block:
    1. Depthwise Conv 3x3
    2. BN + GELU
    3. Pointwise Conv 1x1 (expansion)
    4. BN
    5. Squeeze-and-Excitation
    6. Pointwise Conv 1x1 (projection)
    7. BN
    8. Residual connection (if channels match)
    """
    def __init__(self, in_channels, out_channels, expansion=4, drop_path_rate=0.0):
        super().__init__()
        mid_channels = in_channels * expansion
        self.use_residual = (in_channels == out_channels)
        
        # Expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.GELU()
        
        # Depthwise
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, groups=mid_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        
        # SE
        self.se = SEBlock(mid_channels)
        
        # Projection
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Drop path
        self.drop_path = nn.Identity() if drop_path_rate == 0.0 else DropPath(drop_path_rate)

    def forward(self, x):
        shortcut = x
        
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.act(y)
        
        y = self.conv2(y)
        y = self.bn2(y)
        
        y = self.se(y)
        
        y = self.conv3(y)
        y = self.bn3(y)
        
        y = self.drop_path(y)
        
        if self.use_residual:
            y = y + shortcut
        return y

class DropPath(nn.Module):
    """Stochastic Depth (Drop Path)."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # Architecture:
        # Stem: 3 -> 32
        # Stage 1: 32 -> 64 (2x downsample)
        # Stage 2: 64 -> 128 (2x downsample)
        # Stage 3: 128 -> 256 (2x downsample)
        # Head: GAP -> FC
        
        # Unique channel progression: 32, 64, 128, 256 (different from 64-128-256-512)
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU()
        )
        
        # Stage 1: 32 -> 64
        self.stage1 = nn.Sequential(
            EfficientBlock(32, 32, expansion=4, drop_path_rate=0.0),
            EfficientBlock(32, 32, expansion=4, drop_path_rate=0.0),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            EfficientBlock(64, 64, expansion=4, drop_path_rate=0.0),
            EfficientBlock(64, 64, expansion=4, drop_path_rate=0.0),
        )
        
        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            EfficientBlock(64, 64, expansion=4, drop_path_rate=0.0),
            EfficientBlock(64, 64, expansion=4, drop_path_rate=0.0),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            EfficientBlock(128, 128, expansion=4, drop_path_rate=0.0),
            EfficientBlock(128, 128, expansion=4, drop_path_rate=0.0),
        )
        
        # Stage 3: 128 -> 256
        self.stage3 = nn.Sequential(
            EfficientBlock(128, 128, expansion=4, drop_path_rate=0.0),
            EfficientBlock(128, 128, expansion=4, drop_path_rate=0.0),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            EfficientBlock(256, 256, expansion=4, drop_path_rate=0.0),
            EfficientBlock(256, 256, expansion=4, drop_path_rate=0.0),
        )
        
        # Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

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