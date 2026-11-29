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

class GELU(nn.Module):
    def __init__(self):
        super(GELU, self).__init__()
    def forward(self, x):
        return F.gelu(x)

class MBConvBlock(nn.Module):
    """MobileNetV2-style Inverted Residual Block with SE attention."""
    def __init__(self, in_ch, out_ch, expansion=4, se_ratio=4, drop_path_prob=0.0):
        super(MBConvBlock, self).__init__()
        expanded = in_ch * expansion
        
        # 1x1 expand
        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, expanded, kernel_size=1, bias=False),
            nn.BatchNorm2d(expanded),
            GELU()
        )
        
        # 3x3 depthwise
        self.depthwise = nn.Sequential(
            nn.Conv2d(expanded, expanded, kernel_size=3, padding=1, groups=expanded, bias=False),
            nn.BatchNorm2d(expanded),
            GELU()
        )
        
        # SE Block
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(expanded, max(1, expanded // se_ratio)),
            GELU(),
            nn.Linear(max(1, expanded // se_ratio), expanded),
            nn.Sigmoid()
        )
        
        # 1x1 project
        self.project = nn.Sequential(
            nn.Conv2d(expanded, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        self.drop_path = DropPath(drop_path_prob)
        self.has_skip = (in_ch == out_ch)
        if not self.has_skip:
            self.skip_proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = x
        out = self.expand(x)
        out = self.depthwise(out)
        
        # Apply SE
        b, c, _, _ = out.size()
        se_out = self.se(out).view(b, c, 1, 1)
        out = out * se_out
        
        out = self.project(out)
        out = self.drop_path(out)
        
        if self.has_skip:
            out = out + identity
        else:
            out = out + self.skip_proj(identity)
            
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32
        # Stage 1: 32 ch, 32x32 (2 blocks)
        # Stage 2: 64 ch, 16x16 (3 blocks)
        # Stage 3: 128 ch, 8x8 (4 blocks)
        # Stage 4: 256 ch, 4x4 (2 blocks)
        # Head: GAP -> FC -> 10
        
        # This channel progression (32, 64, 128, 256) is distinct from previous 48/96/192/384.
        # Using MBConv (Inverted Residuals) instead of Fractal/Depthwise-Separable direct convs.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            GELU()
        )
        
        # Stage 1: 32x32, 32 channels
        self.stage1 = nn.Sequential(
            MBConvBlock(32, 32, expansion=4, drop_path_prob=0.0),
            MBConvBlock(32, 32, expansion=4, drop_path_prob=0.0)
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            GELU()
        )
        
        # Stage 2: 16x16, 64 channels
        self.stage2 = nn.Sequential(
            MBConvBlock(64, 64, expansion=4, drop_path_prob=0.05),
            MBConvBlock(64, 64, expansion=4, drop_path_prob=0.05),
            MBConvBlock(64, 64, expansion=4, drop_path_prob=0.05)
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            GELU()
        )
        
        # Stage 3: 8x8, 128 channels
        self.stage3 = nn.Sequential(
            MBConvBlock(128, 128, expansion=4, drop_path_prob=0.1),
            MBConvBlock(128, 128, expansion=4, drop_path_prob=0.1),
            MBConvBlock(128, 128, expansion=4, drop_path_prob=0.1),
            MBConvBlock(128, 128, expansion=4, drop_path_prob=0.1)
        )
        
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            GELU()
        )
        
        # Stage 4: 4x4, 256 channels
        self.stage4 = nn.Sequential(
            MBConvBlock(256, 256, expansion=4, drop_path_prob=0.15),
            MBConvBlock(256, 256, expansion=4, drop_path_prob=0.15)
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