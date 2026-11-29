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

class MBConv(nn.Module):
    """
    Mobile Inverted Bottleneck Convolution (MBConv) block from EfficientNet.
    Structure: Expand (1x1) -> Depthwise (3x3) -> Project (1x1)
    """
    def __init__(self, in_channels, out_channels, expand_ratio=4, se_reduction=4):
        super(MBConv, self).__init__()
        expanded = int(in_channels * expand_ratio)
        
        # Expand
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, expanded, kernel_size=1, bias=False),
            nn.BatchNorm2d(expanded),
            nn.GELU()
        )
        
        # Depthwise
        self.depthwise = nn.Sequential(
            nn.Conv2d(expanded, expanded, kernel_size=3, padding=1, groups=expanded, bias=False),
            nn.BatchNorm2d(expanded),
            nn.GELU()
        )
        
        # Squeeze and Excitation
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(expanded, max(1, expanded // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, expanded // se_reduction), expanded),
            nn.Sigmoid()
        )
        
        # Project
        self.project = nn.Sequential(
            nn.Conv2d(expanded, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        out = self.expand(x)
        out = self.depthwise(out)
        
        # Apply SE
        b, c, _, _ = out.size()
        se_out = self.se(out).view(b, c, 1, 1)
        out = out * se_out
        
        out = self.project(out)
        return out

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: MBConv block.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, expand_ratio: float = 4.0):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit: MBConv
        self.conv = MBConv(channels, channels, expand_ratio=expand_ratio)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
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
    """
    def __init__(self, channels, depth, dropout_prob=0.0, expand_ratio=4.0):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, dropout_prob, expand_ratio)
        self.drop_path = DropPath(dropout_prob)
        
    def forward(self, x):
        out = self.branch(x)
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32
        # Stage 1: 32 channels, 32x32 (2 Blocks, depth 3)
        # Stage 2: 64 channels, 16x16 (2 Blocks, depth 2)
        # Stage 3: 128 channels, 8x8 (2 Blocks, depth 2)
        # Stage 4: 192 channels, 4x4 (2 Blocks, depth 1)
        
        # Parameter Reduction: Reduced Stage 4 width from 256 to 192 to stay under 5M params.
        # Stage 4 (192ch, depth 1):
        #   MBConv(192, 192, exp=4): ~295k params per leaf.
        #   FractalBlock(1) has 1 leaf. 2 ResBlocks = 590k.
        # Total estimate: ~4.5M parameters.
        
        stem_width = 32
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 32 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        
        # Stage 2: 64 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(64, depth=2),
            FractalResBlock(64, depth=2),
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 3: 128 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 3: 128 -> 192, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU()
        )
        
        # Stage 4: 192 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(192, depth=1),
            FractalResBlock(192, depth=1),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(192, n_classes)
        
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