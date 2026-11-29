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
    def forward(self, x):
        return F.gelu(x)

class ConvBlock(nn.Module):
    """
    Standard Conv -> BN -> Activation block.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, activation=GELU):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = activation()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class FractalResBlock(nn.Module):
    """
    A hybrid block that combines the Fractal structure (from Model 1) with standard Conv residual connections.
    This aims to capture the efficiency of the fractal depthwise-separable path while maintaining the 
    robust feature extraction of standard convolutions via the residual stream.
    """
    def __init__(self, channels, fractal_depth=2, se_reduction=8):
        super(FractalResBlock, self).__init__()
        
        # Branch 1: The Fractal Path (Depthwise Separable based)
        # We simplify the fractal recursion slightly to avoid excessive parameter bloat in the leaf nodes
        # while keeping the "split and merge" logic which seemed effective in Model 1.
        self.fractal_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        # Branch 2: Standard Conv Path (3x3)
        # This provides a direct spatial mixing path that is often more stable than pure depthwise.
        self.conv_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            GELU()
        )
        
        # SE Block for channel attention
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(1, channels // se_reduction)),
            GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )
        
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        # Combine outputs of the two branches
        out_fractal = self.fractal_branch(x)
        out_conv = self.conv_branch(x)
        
        # Sum the branches
        out = out_fractal + out_conv
        
        # Apply SE
        b, c, h, w = out.size()
        y = self.se(out).view(b, c, 1, 1)
        out = out * y
        
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32 (Very light stem to preserve spatial info)
        # Stage 1: 32 channels, 32x32 (2 Hybrid Blocks)
        # Stage 2: 64 channels, 16x16 (2 Hybrid Blocks)
        # Stage 3: 128 channels, 8x8 (2 Hybrid Blocks)
        # Stage 4: 256 channels, 4x4 (2 Hybrid Blocks)
        #
        # This uses a 32-64-128-256 progression, which is distinct from the 64-128-256-512 standard
        # and distinct from the 48-96-192-384 used in the model to improve.
        # The use of Hybrid Blocks (Fractal + Conv) differentiates it from the pure Fractal blocks in the model to improve.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            GELU()
        )
        
        # Stage 1: 32 channels
        self.stage1 = nn.Sequential(
            FractalResBlock(32),
            FractalResBlock(32),
        )
        
        # Transition 1: 32 -> 64, stride 2
        self.trans1 = ConvBlock(32, 64, kernel_size=3, stride=2, padding=1)
        
        # Stage 2: 64 channels
        self.stage2 = nn.Sequential(
            FractalResBlock(64),
            FractalResBlock(64),
        )
        
        # Transition 2: 64 -> 128, stride 2
        self.trans2 = ConvBlock(64, 128, kernel_size=3, stride=2, padding=1)
        
        # Stage 3: 128 channels
        self.stage3 = nn.Sequential(
            FractalResBlock(128),
            FractalResBlock(128),
        )
        
        # Transition 3: 128 -> 256, stride 2
        self.trans3 = ConvBlock(128, 256, kernel_size=3, stride=2, padding=1)
        
        # Stage 4: 256 channels
        self.stage4 = nn.Sequential(
            FractalResBlock(256),
            FractalResBlock(256),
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