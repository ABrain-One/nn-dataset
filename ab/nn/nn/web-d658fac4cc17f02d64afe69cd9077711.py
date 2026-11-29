import torch
import torch.nn as nn
import torch.nn.functional as F
import math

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

class FractalUnit(nn.Module):
    """
    Atomic unit: Depthwise Separable Conv (DW -> PW) + BN + SiLU.
    This is the core computational block from Model 1 (74.66%), which showed strong performance
    with low parameter count.
    """
    def __init__(self, channels):
        super().__init__()
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = self.dw_conv(x)
        out = self.bn_dw(out)
        out = self.act(out)
        out = self.pw_conv(out)
        out = self.bn_pw(out)
        return out

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    If depth > 1, it splits into a left branch and a right branch (which is a serial chain of 2 units),
    processes them, and joins them via averaging.
    If depth == 1, it is a single FractalUnit.
    """
    def __init__(self, depth, channels, drop_prob=0.0):
        super().__init__()
        self.depth = depth
        self.channels = channels
        
        if self.depth == 1:
            self.unit = FractalUnit(channels)
            self.drop_path = DropPath(drop_prob)
        else:
            self.left = FractalBlock(self.depth - 1, channels, drop_prob)
            self.right_1 = FractalBlock(self.depth - 1, channels, drop_prob)
            self.right_2 = FractalBlock(self.depth - 1, channels, drop_prob)
            self.drop_path = DropPath(drop_prob)

    def forward(self, x):
        if self.depth == 1:
            out = self.unit(x)
            return self.drop_path(out)
        
        out_left = self.left(x)
        # Right branch is a serial composition: right_2(right_1(x))
        out_right = self.right_2(self.right_1(x))
        
        # Join via averaging
        out = (out_left + out_right) / 2.0
        return self.drop_path(out)

class AttentionBlock(nn.Module):
    """
    A lightweight attention block inspired by the implicit attention in Model 2 (69.03%) 
    and the SE block in Design 3, but optimized for efficiency.
    Uses a 1x1 conv to project to a smaller dimension, then back, with SiLU.
    """
    def __init__(self, channels, reduction=8):
        super(AttentionBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, max(8, channels // reduction), kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(max(8, channels // reduction), channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y.expand_as(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # Architecture:
        # Stem: 3 -> 48
        # Stage 1: 48 -> 96 (2x downsample)
        # Stage 2: 96 -> 192 (2x downsample)
        # Stage 3: 192 -> 384 (2x downsample)
        # Head: GAP -> FC
        
        # We use a unique channel progression: 48, 96, 192, 384
        # This avoids the standard 64-128-256-512.
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, 32x32 -> 16x16
        # Use Fractal Blocks with depth=2 for early features.
        self.stage1 = nn.Sequential(
            FractalBlock(2, 48, drop_prob=0.0),
            FractalBlock(2, 48, drop_prob=0.0),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            FractalBlock(2, 96, drop_prob=0.0),
            FractalBlock(2, 96, drop_prob=0.0),
        )
        
        # Stage 2: 96 channels, 16x16 -> 8x8
        # Increase depth to 3 for more capacity.
        self.stage2 = nn.Sequential(
            FractalBlock(3, 96, drop_prob=0.0),
            FractalBlock(3, 96, drop_prob=0.0),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            FractalBlock(3, 192, drop_prob=0.0),
            FractalBlock(3, 192, drop_prob=0.0),
        )
        
        # Stage 3: 192 channels, 8x8 -> 4x4
        # Use depth=2 to save parameters, as channels are higher.
        self.stage3 = nn.Sequential(
            FractalBlock(2, 192, drop_prob=0.0),
            FractalBlock(2, 192, drop_prob=0.0),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
            FractalBlock(2, 384, drop_prob=0.0),
            FractalBlock(2, 384, drop_prob=0.0),
        )
        
        # Attention Head: Apply attention before global pooling to refine features
        self.attention_head = AttentionBlock(384, reduction=8)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
        # Apply attention to the final feature map
        x = self.attention_head(x)
        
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