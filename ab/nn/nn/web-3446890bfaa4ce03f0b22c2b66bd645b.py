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

class CouplingLayer(nn.Module):
    """
    A single coupling function F or G from iRevNet (P2).
    Structure: Depthwise Conv 3x3 -> BN -> GELU -> Pointwise Conv 1x1 -> BN -> GELU
    This is a lightweight non-linear transformation applied to half the channels.
    """
    def __init__(self, channels):
        super(CouplingLayer, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)

class InvertibleBlock(nn.Module):
    """
    Invertible Coupling Block inspired by iRevNet (P2).
    Splits channels into two halves (x1, x2) and applies:
        y1 = x1 + F(x2)
        y2 = x2 + G(y1)
    This ensures strict invertibility: x2 = y2 - G(y1), x1 = y1 - F(x2).
    We include SE attention on the full output for channel re-weighting.
    """
    def __init__(self, channels, se_reduction=8):
        super(InvertibleBlock, self).__init__()
        assert channels % 2 == 0, "Channels must be even for channel splitting"
        half_ch = channels // 2

        self.F = CouplingLayer(half_ch)
        self.G = CouplingLayer(half_ch)
        self.drop_path = DropPath(0.0)

        # SE Block applied to the full output
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.se_fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Split into two halves along channel dimension
        x1, x2 = x.chunk(2, dim=1)

        # Coupling: y1 = x1 + F(x2), y2 = x2 + G(y1)
        y1 = x1 + self.F(x2)
        y2 = x2 + self.G(y1)

        # Concatenate back
        out = torch.cat([y1, y2], dim=1)

        # Apply SE attention
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.se_fc(y).view(b, c, 1, 1)
        out = out * y

        out = self.drop_path(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10

        # Architecture: iRevNet-style invertible coupling blocks
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 invertible blocks)
        # Stage 2: 128 channels, 16x16 (2 invertible blocks)
        # Stage 3: 256 channels, 8x8 (2 invertible blocks)
        # Stage 4: 512 channels, 4x4 (2 invertible blocks)

        stem_width = 64

        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )

        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            InvertibleBlock(stem_width),
            InvertibleBlock(stem_width),
            InvertibleBlock(stem_width),
        )

        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )

        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            InvertibleBlock(128),
            InvertibleBlock(128),
        )

        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )

        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            InvertibleBlock(256),
            InvertibleBlock(256),
        )

        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )

        # Stage 4: 512 channels, 4x4
        self.stage4 = nn.Sequential(
            InvertibleBlock(512),
            InvertibleBlock(512),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, n_classes)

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