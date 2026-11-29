import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth (Drop Path)"""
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

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block"""
    def __init__(self, channels, reduction=8):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(8, channels // reduction)),
            nn.SiLU(inplace=True),
            nn.Linear(max(8, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case (depth=1): Depthwise Separable Conv (DW + PW) + BN + SiLU.
    Recursive case: Splits into Left and Right (serial) branches, processes them, and joins via average.
    This is the core structural idea from Model 1 (74.66%), but simplified and optimized for parameter efficiency.
    """
    def __init__(self, depth: int, channels: int, drop_prob: float = 0.0):
        super().__init__()
        self.depth = int(depth)
        self.channels = int(channels)

        # Base unit: Depthwise Separable
        self.dw_conv = nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1, groups=self.channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(self.channels)
        self.conv_pw = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(self.channels)
        self.act = nn.SiLU(inplace=True)
        
        self.drop_path = DropPath(drop_prob)

        if self.depth > 1:
            self.left = FractalBlock(self.depth - 1, self.channels, drop_prob)
            self.right_1 = FractalBlock(self.depth - 1, self.channels, drop_prob)
            self.right_2 = FractalBlock(self.depth - 1, self.channels, drop_prob)
        else:
            self.left = None
            self.right_1 = None
            self.right_2 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.depth == 1:
            out = self.dw_conv(x)
            out = self.bn_dw(out)
            out = self.act(out)
            out = self.conv_pw(out)
            out = self.bn_pw(out)
            out = self.act(out)
            return self.drop_path(out)
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        # Join via averaging
        out = (out_left + out_right) / 2.0
        return self.drop_path(out)

class HybridBlock(nn.Module):
    """
    A hybrid block that combines the Fractal structure with Squeeze-and-Excitation (SE) attention.
    This aims to capture the "attention" benefit of Model 2 (69.03%) and the "recursive depth" of Model 1.
    """
    def __init__(self, channels, depth=2, drop_prob=0.0):
        super(HybridBlock, self).__init__()
        self.fractal = FractalBlock(depth, channels, drop_prob)
        self.se = SEBlock(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        out = self.fractal(x)
        out = self.se(out)
        out = self.act(out)
        # Residual connection
        out = out + x
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        if len(in_shape) == 3:
            in_channels = in_shape[0]
        elif len(in_shape) == 4:
            in_channels = in_shape[1]
        else:
            in_channels = 3

        # Channel Progression: 48 -> 96 -> 192 -> 384
        # This matches the model to improve's channel counts to ensure fair comparison of structure,
        # but uses a mix of Fractal (Model 1) and SE (Model 2) blocks.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, 32x32 -> 16x16
        # Use Hybrid Blocks with depth=2 for early features.
        self.stage1 = nn.Sequential(
            HybridBlock(48, depth=2, drop_prob=0.0),
            HybridBlock(48, depth=2, drop_prob=0.0),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            HybridBlock(96, depth=2, drop_prob=0.0),
            HybridBlock(96, depth=2, drop_prob=0.0),
        )
        
        # Stage 2: 96 channels, 16x16 -> 8x8
        # Increase depth to 3 for more capacity.
        self.stage2 = nn.Sequential(
            HybridBlock(96, depth=3, drop_prob=0.0),
            HybridBlock(96, depth=3, drop_prob=0.0),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            HybridBlock(192, depth=3, drop_prob=0.0),
            HybridBlock(192, depth=3, drop_prob=0.0),
        )
        
        # Stage 3: 192 channels, 8x8 -> 4x4
        # Use depth=2 to save parameters, as channels are higher.
        self.stage3 = nn.Sequential(
            HybridBlock(192, depth=2, drop_prob=0.0),
            HybridBlock(192, depth=2, drop_prob=0.0),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
            HybridBlock(384, depth=2, drop_prob=0.0),
            HybridBlock(384, depth=2, drop_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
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