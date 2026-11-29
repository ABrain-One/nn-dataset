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

class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class GhostModule(nn.Module):
    """
    Ghost Module from GhostNet (P1, P2).
    Generates 'ghost' feature maps using cheap linear operations (depthwise conv)
    based on a set of intrinsic feature maps (standard conv).
    """
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, ghost_mult=2):
        super(GhostModule, self).__init__()
        self.ghost_mult = ghost_mult
        self.cheap_out_channels = out_channels // ghost_mult
        self.ghost_out_channels = out_channels - self.cheap_out_channels
        
        # Intrinsic feature maps (standard conv)
        self.primary = nn.Conv2d(
            in_channels, 
            self.cheap_out_channels, 
            kernel_size, 
            stride, 
            padding, 
            bias=False
        )
        
        # Ghost feature maps (cheap depthwise conv)
        # Depthwise conv requires groups=in_channels
        self.ghost = nn.Conv2d(
            self.cheap_out_channels, 
            self.ghost_out_channels, 
            kernel_size=1, 
            stride=1, 
            padding=0, 
            groups=self.cheap_out_channels, 
            bias=False
        )
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.primary(x)
        # Apply cheap operation to generate ghost features
        x_ghost = self.ghost(x)
        x = torch.cat([x, x_ghost], dim=1)
        x = self.bn(x)
        x = self.act(x)
        return x

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Ghost Module (Intrinsic + Ghost features).
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, ghost_mult: int = 2):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Using Ghost Module to generate more features from cheap operations (P1)
        # This allows for higher effective channel capacity or richer features
        # without the computational cost of a full standard convolution.
        self.conv = GhostModule(
            in_channels=channels, 
            out_channels=channels, 
            kernel_size=3, 
            stride=1, 
            padding=1, 
            ghost_mult=ghost_mult
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, ghost_mult)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, ghost_mult)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, ghost_mult)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes SE (Squeeze-and-Excitation) block for channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8, ghost_mult=2):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, ghost_mult)
        self.drop_path = DropPath(0.0)
        
        # SE Block
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.branch(x)
        # Apply SE
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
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
        # Stem: 3 -> 64 (Standard Conv)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Integration of Ghost Modules in FractalBlock leaves.
        # Rationale: GhostNet (P1) proposes generating feature maps via cheap linear operations
        # (depthwise convs) from intrinsic feature maps. This increases the number of features
        # available to the network without a proportional increase in FLOPs/parameters compared
        # to standard convs. This "feature richness" from cheap ops can help the network
        # converge faster in a single epoch by providing more diverse low-level and mid-level
        # representations efficiently.
        
        # Width Adjustment: Reduced channel widths (64/96/192/384) to keep parameter count
        # under the 5,000,000 limit while maintaining the fractal structure and Ghost modules.
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3, ghost_mult=2),
            FractalResBlock(stem_width, depth=3, ghost_mult=2),
            FractalResBlock(stem_width, depth=3, ghost_mult=2),
        )
        
        # Transition 1: 64 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU()
        )
        
        # Stage 2: 96 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2, ghost_mult=2),
            FractalResBlock(96, depth=2, ghost_mult=2),
        )
        
        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU()
        )
        
        # Stage 3: 192 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=2, ghost_mult=2),
            FractalResBlock(192, depth=2, ghost_mult=2),
        )
        
        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        
        # Stage 4: 384 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1, ghost_mult=2),
            FractalResBlock(384, depth=1, ghost_mult=2),
        )
        
        # Global Context Aggregator (GCA)
        # Replaces simple Global Average Pooling with a context-aware aggregation
        self.gca = nn.Sequential(
            nn.Linear(384, 96),
            nn.GELU(),
            nn.Linear(96, 384),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Linear(384, n_classes)
        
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
        
        # Apply Global Context Attention before pooling
        b, c, h, w = x.size()
        x_pooled = x.mean(dim=[2, 3])
        context = self.gca(x_pooled)
        context = context.view(b, c, 1, 1)
        x = x * context
        
        x = x.mean(dim=[2, 3])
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