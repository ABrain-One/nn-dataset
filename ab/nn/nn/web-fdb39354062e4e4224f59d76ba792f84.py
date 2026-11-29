import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Core Modules ---

class GELU(nn.Module):
    """
    Gaussian Error Linear Unit.
    Often slightly better than ReLU/SiLU in deeper networks or when combined with attention.
    """
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return F.gelu(x)

class DepthwiseConv3x3(nn.Module):
    """
    Efficient depthwise convolution with BatchNorm.
    """
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)
    def forward(self, x):
        return self.bn(self.conv(x))

class FractalUnit(nn.Module):
    """
    The core recursive unit derived from Model 1, but modified:
    1. Uses GELU instead of SiLU for smoother gradients.
    2. The 'Leaf' (base case) is a Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN.
    3. The recursive structure maintains the fractal topology (Left vs Right-Right).
    4. Uses a simple sum for joining branches (DropPath is disabled/zeroed for stability in 1-epoch training).
    """
    def __init__(self, n_columns: int, channels: int):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Leaf Processing: Depthwise -> BN -> GELU -> Pointwise -> BN
        self.leaf = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        if self.n_columns > 1:
            self.left = FractalUnit(self.n_columns - 1, channels)
            self.right_1 = FractalUnit(self.n_columns - 1, channels)
            self.right_2 = FractalUnit(self.n_columns - 1, channels)
            # Joining layer: A simple 1x1 conv to mix the summed branches
            self.join_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
            self.join_bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        if self.n_columns == 1:
            return self.leaf(x)
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        
        # Sum the branches, then project to maintain channel dim and stability
        combined = out_left + out_right
        return self.join_bn(self.join_conv(combined))

class AttentionBlock(nn.Module):
    """
    Lightweight Channel Attention (SE-like) but with GELU and a different reduction ratio.
    Applied after the FractalUnit in the residual block.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class FractalResBlock(nn.Module):
    """
    Residual block containing a FractalUnit.
    Structure: x + (FractalUnit(x) * Attention(FractalUnit(x)))
    """
    def __init__(self, channels, depth):
        super().__init__()
        self.fractal = FractalUnit(depth, channels)
        self.attention = AttentionBlock(channels, reduction=16)
        
    def forward(self, x):
        out = self.fractal(x)
        out = self.attention(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 40 (Light stem, GELU)
        # Stage 1: 40 channels, 32x32 (3 Fractal Res Blocks, depth 2)
        # Stage 2: 80 channels, 16x16 (3 Fractal Res Blocks, depth 2)
        # Stage 3: 160 channels, 8x8 (3 Fractal Res Blocks, depth 3)
        # Stage 4: 320 channels, 4x4 (2 Fractal Res Blocks, depth 2)
        
        # Channel progression (40, 80, 160, 320) is distinct from 64-128-256-512 and 48-96-192-384.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            GELU()
        )
        
        # Stage 1: 40 channels
        self.stage1 = nn.Sequential(
            FractalResBlock(40, depth=2),
            FractalResBlock(40, depth=2),
            FractalResBlock(40, depth=2),
        )
        
        # Transition 1: 40 -> 80, stride 2
        self.trans1 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            GELU()
        )
        
        # Stage 2: 80 channels
        self.stage2 = nn.Sequential(
            FractalResBlock(80, depth=2),
            FractalResBlock(80, depth=2),
            FractalResBlock(80, depth=2),
        )
        
        # Transition 2: 80 -> 160, stride 2
        self.trans2 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            GELU()
        )
        
        # Stage 3: 160 channels
        # Depth 3 for more complexity
        self.stage3 = nn.Sequential(
            FractalResBlock(160, depth=3),
            FractalResBlock(160, depth=3),
            FractalResBlock(160, depth=3),
        )
        
        # Transition 3: 160 -> 320, stride 2
        self.trans3 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            GELU()
        )
        
        # Stage 4: 320 channels
        self.stage4 = nn.Sequential(
            FractalResBlock(320, depth=2),
            FractalResBlock(320, depth=2),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
        # Initialization
        self._init_weights()
        self.to(device)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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