import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel recalibration."""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        mid = max(channels // reduction, 4)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y

class InvertedResidualBlock(nn.Module):
    """
    MobileNetV2-style inverted residual block.
    1x1 expand -> 3x3 depthwise -> 1x1 project -> SE -> Residual
    """
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=6, se_reduction=16):
        super(InvertedResidualBlock, self).__init__()
        self.use_residual = (stride == 1 and in_channels == out_channels)
        expanded = in_channels * expand_ratio
        
        # Expand
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, expanded, kernel_size=1, bias=False),
            nn.BatchNorm2d(expanded),
            nn.SiLU(inplace=True)
        )
        
        # Depthwise
        self.dw_conv = nn.Sequential(
            nn.Conv2d(expanded, expanded, kernel_size=3, stride=stride, padding=1, groups=expanded, bias=False),
            nn.BatchNorm2d(expanded),
            nn.SiLU(inplace=True)
        )
        
        # Project
        self.project = nn.Sequential(
            nn.Conv2d(expanded, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        # SE
        self.se = SEBlock(out_channels, se_reduction)
        
    def forward(self, x):
        out = self.expand(x)
        out = self.dw_conv(out)
        out = self.project(out)
        out = self.se(out)
        
        if self.use_residual:
            out += x
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input dimensions
        if len(in_shape) == 3:
            # Assume (C, H, W) or (H, W, C)
            # Standard CIFAR is 3, 32, 32
            if in_shape[0] == 3:
                c, h, w = in_shape
            else:
                h, w, c = in_shape
        else:
            c, h, w = 3, 32, 32
            
        # Architecture:
        # Stem: 3 -> 32 (stride 1)
        # Stage 1: 32 -> 32 (stride 1, 3 blocks)
        # Stage 2: 32 -> 64 (stride 2, 4 blocks)
        # Stage 3: 64 -> 128 (stride 2, 4 blocks)
        # Stage 4: 128 -> 256 (stride 2, 4 blocks)
        # Head: GAP -> FC
        
        # Channel progression: 32, 64, 128, 256 (avoids 64-128-256-512 start)
        # Uses Inverted Residuals (MobileNetV2 style) with SE blocks
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 32
        self.stage1 = nn.Sequential(
            InvertedResidualBlock(32, 32, stride=1, expand_ratio=6),
            InvertedResidualBlock(32, 32, stride=1, expand_ratio=6),
            InvertedResidualBlock(32, 32, stride=1, expand_ratio=6),
        )
        
        # Stage 2: 32 -> 64
        self.stage2 = nn.Sequential(
            InvertedResidualBlock(32, 64, stride=2, expand_ratio=6),
            InvertedResidualBlock(64, 64, stride=1, expand_ratio=6),
            InvertedResidualBlock(64, 64, stride=1, expand_ratio=6),
            InvertedResidualBlock(64, 64, stride=1, expand_ratio=6),
        )
        
        # Stage 3: 64 -> 128
        self.stage3 = nn.Sequential(
            InvertedResidualBlock(64, 128, stride=2, expand_ratio=6),
            InvertedResidualBlock(128, 128, stride=1, expand_ratio=6),
            InvertedResidualBlock(128, 128, stride=1, expand_ratio=6),
            InvertedResidualBlock(128, 128, stride=1, expand_ratio=6),
        )
        
        # Stage 4: 128 -> 256
        self.stage4 = nn.Sequential(
            InvertedResidualBlock(128, 256, stride=2, expand_ratio=6),
            InvertedResidualBlock(256, 256, stride=1, expand_ratio=6),
            InvertedResidualBlock(256, 256, stride=1, expand_ratio=6),
            InvertedResidualBlock(256, 256, stride=1, expand_ratio=6),
        )
        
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