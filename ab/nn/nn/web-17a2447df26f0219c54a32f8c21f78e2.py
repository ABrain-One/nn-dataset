import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth."""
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

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block from Model 1.
    Structure: 
    If n=1: Conv(DW) -> Conv(PW) -> BN -> SiLU
    If n>1: Join([Left(x), Right1(Right2(x))])
    This provides deep, recursive feature mixing with minimal parameters.
    """
    def __init__(self, n_columns, channels, dropout_prob):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)
        
        # Base leaf: Depthwise + Pointwise
        # Using SiLU to match the strong performance of Model 1
        self.conv_leaf = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv_leaf(x)
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        
        # Join mechanism: Average of active paths (with stochastic depth)
        return self.join([out_left, out_right])

class FractalDropPath(nn.Module):
    """
    Custom Join/DropPath for Fractal Blocks.
    Averages the inputs, applying stochastic depth during training.
    """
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input shape: (C, H, W)
        c_in = in_shape[1]
        
        # Architecture Design:
        # Combines the recursive depth of Model 1 (FractalBlocks) with 
        # a distinct channel progression and stem/head structure.
        
        # Channel Progression: 40 -> 80 -> 160 -> 320
        # This is distinct from 64-128-256-512 (Model 3/4), 48-96-192-384 (Model to improve/Design 1), 
        # and 32-64-128-256 (Design 2/3).
        
        # Stem: 3 -> 40
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 channels, Resolution H
        # 2 Fractal Blocks (depth 2 each)
        self.stage1 = nn.Sequential(
            FractalBlock(2, 40, 0.0),
            FractalBlock(2, 40, 0.0),
            nn.AvgPool2d(2), # Downsample to H/2
        )
        
        # Transition 40 -> 80
        self.trans1 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=1, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 80 channels, Resolution H/2
        # 3 Fractal Blocks (depth 2 each)
        self.stage2 = nn.Sequential(
            FractalBlock(2, 80, 0.0),
            FractalBlock(2, 80, 0.0),
            FractalBlock(2, 80, 0.0),
            nn.AvgPool2d(2), # Downsample to H/4
        )
        
        # Transition 80 -> 160
        self.trans2 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 160 channels, Resolution H/4
        # 4 Fractal Blocks (depth 2 each)
        self.stage3 = nn.Sequential(
            FractalBlock(2, 160, 0.0),
            FractalBlock(2, 160, 0.0),
            FractalBlock(2, 160, 0.0),
            FractalBlock(2, 160, 0.0),
            nn.AvgPool2d(2), # Downsample to H/8
        )
        
        # Transition 160 -> 320
        self.trans3 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 320 channels, Resolution H/8
        # 3 Fractal Blocks (depth 2 each)
        self.stage4 = nn.Sequential(
            FractalBlock(2, 320, 0.0),
            FractalBlock(2, 320, 0.0),
            FractalBlock(2, 320, 0.0),
        )
        
        # Head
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