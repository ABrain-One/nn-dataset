import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Helper Modules ---

class DropPath(nn.Module):
    """Stochastic Depth (DropPath)"""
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

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block"""
    def __init__(self, channels, reduction=8):
        super(SEBlock, self).__init__()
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

# --- Core Blocks ---

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> BN -> SiLU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them via mean.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            # Note: Using standard addition instead of FractalDropPath for stability and simplicity in join

    def forward(self, x):
        if self.n_columns == 1: 
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        # Join operation: Simple addition (normalized by 2 to maintain scale)
        return (out_left + out_right) * 0.5

class HybridResBlock(nn.Module):
    """
    Hybrid Residual Block:
    Combines FractalBlock (spatial recursion) with a Parallel Conv Branch.
    Structure:
      Input
      |
      +---> FractalBlock (Depth D) ---> SE ---> (+) ---> Output
      |
      +---> Conv3x3 (Parallel) ------> SE ---> (+) ---> Output
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(HybridResBlock, self).__init__()
        
        # Branch 1: Fractal
        self.fractal_branch = FractalBlock(depth, channels, 0.0)
        
        # Branch 2: Standard Conv (for capturing non-fractal features)
        # Using a single 3x3 conv with BN and SiLU to keep params low
        self.conv_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        # Shared SE Block applied to the sum? Or separate?
        # Let's apply SE to the final sum to modulate the combined features.
        self.se = SEBlock(channels, se_reduction)
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        out_f = self.fractal_branch(x)
        out_c = self.conv_branch(x)
        out = out_f + out_c
        out = self.se(out)
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Reduced Channel Progression to fit under 5M parameters
        # Previous: 50, 100, 200, 400 (5.29M params)
        # New: 40, 80, 160, 320
        # Scaling factor approx (40/50)^2 = 0.64
        # Expected params: ~3.4M
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 channels, 32x32
        self.stage1 = nn.Sequential(
            HybridResBlock(40, depth=2),
            HybridResBlock(40, depth=2),
        )
        
        # Transition 1: 40 -> 80, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 80 channels, 16x16
        self.stage2 = nn.Sequential(
            HybridResBlock(80, depth=2),
            HybridResBlock(80, depth=2),
        )
        
        # Transition 2: 80 -> 160, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 160 channels, 8x8
        self.stage3 = nn.Sequential(
            HybridResBlock(160, depth=3),
            HybridResBlock(160, depth=3),
        )
        
        # Transition 3: 160 -> 320, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 320 channels, 4x4
        self.stage4 = nn.Sequential(
            HybridResBlock(320, depth=2),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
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