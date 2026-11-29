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

class EfficientBlock(nn.Module):
    """
    Depthwise Separable Convolution Block with residual connection.
    Used in the 'Efficient' stages.
    """
    def __init__(self, channels, expand_ratio=4, drop_path_prob=0.0):
        super(EfficientBlock, self).__init__()
        hidden_dim = int(channels * expand_ratio)
        
        # Expand
        self.expand = nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.act1 = nn.SiLU(inplace=True)
        
        # Depthwise
        self.depthwise = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.act2 = nn.SiLU(inplace=True)
        
        # Project
        self.project = nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        identity = x
        
        out = self.expand(x)
        out = self.bn1(out)
        out = self.act1(out)
        
        out = self.depthwise(out)
        out = self.bn2(out)
        out = self.act2(out)
        
        out = self.project(out)
        out = self.bn3(out)
        
        out = self.drop_path(out)
        out = out + identity
        return out

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block inspired by Model 1.
    Uses a tree structure of depthwise convs to create diverse receptive fields.
    """
    def __init__(self, depth, channels, drop_path_prob=0.0):
        super(FractalBlock, self).__init__()
        self.depth = depth
        self.channels = channels
        
        if self.depth == 1:
            # Base case: Simple depthwise separable conv
            self.conv = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels)
            )
        else:
            # Recursive case: Split into left and right branches
            self.left = FractalBlock(self.depth - 1, channels, drop_path_prob)
            self.right = FractalBlock(self.depth - 1, channels, drop_path_prob)
            
            # Joining mechanism: Average pooling of the two branches
            # We don't use FractalDropPath here to keep params low and structure simple,
            # but we do use a linear combination via a 1x1 conv on the concatenated features?
            # No, simple average is better for param count.
            # Let's use a 1x1 conv to mix the two branches before adding to identity.
            self.join = nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True)
            )
            self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        if self.depth == 1:
            out = self.conv(x)
            return out + x # Residual connection for base case too? 
            # Model 1 didn't have residual in base, but it's safer. 
            # Let's stick to Model 1's logic: Base returns conv(x). 
            # But for stability, let's add residual.
            return out + x
        else:
            out_left = self.left(x)
            out_right = self.right(x)
            
            # Concatenate and project
            # To save params, we can just average them? 
            # Model 1 used a join that averaged. Let's use a 1x1 conv to learn the mix.
            # Concat: [B, C, H, W] -> [B, 2C, H, W]
            combined = torch.cat([out_left, out_right], dim=1)
            out = self.join(combined)
            
            out = self.drop_path(out)
            return out + x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 32 -> 64 -> 128 -> 256
        # This is distinct from 64-128-256-512.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels, 32x32 spatial
        # Uses Fractal Blocks (from Model 1)
        # Depth 2 Fractal blocks
        self.stage1 = nn.Sequential(
            FractalBlock(depth=2, channels=32, drop_path_prob=0.0),
            FractalBlock(depth=2, channels=32, drop_path_prob=0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 32 -> 64
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 channels, 16x16 spatial
        # Uses Efficient Blocks (from MobileNet-like design, efficient for 1 epoch)
        # Expand ratio 4
        self.stage2 = nn.Sequential(
            EfficientBlock(channels=64, expand_ratio=4, drop_path_prob=0.0),
            EfficientBlock(channels=64, expand_ratio=4, drop_path_prob=0.0),
            EfficientBlock(channels=64, expand_ratio=4, drop_path_prob=0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 64 -> 128
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels, 8x8 spatial
        # Uses a mix of Fractal and Efficient? 
        # Let's use Fractal again for diversity, but deeper?
        # Or just Efficient. Let's use Efficient for stability in high channels.
        self.stage3 = nn.Sequential(
            EfficientBlock(channels=128, expand_ratio=4, drop_path_prob=0.0),
            EfficientBlock(channels=128, expand_ratio=4, drop_path_prob=0.0),
            EfficientBlock(channels=128, expand_ratio=4, drop_path_prob=0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 128 -> 256
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels, 4x4 spatial
        # Final stage: Use a simple conv block to squeeze features
        self.stage4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256)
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