import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth / Drop Path"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.:
            return inputs
        keep_prob = 1 - self.drop_prob
        shape = (inputs.shape[0],) + (1,) * (inputs.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=inputs.dtype, device=inputs.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return inputs * random_tensor

class FractalDropPath(nn.Module):
    """
    Aggregation of multiple inputs with stochastic depth.
    Taken from Model 1.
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

class FractalBlock(nn.Module):
    """
    Recursive fractal block from Model 1.
    n_columns=1: Depthwise Conv + Pointwise Conv + BN + SiLU
    n_columns>1: Recursive split with FractalDropPath
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)  

        # Base unit: Depthwise + Pointwise (Efficient)
        self.conv = nn.Sequential(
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
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input channels
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        
        # Unique Channel Progression: 40, 80, 160, 320
        # Avoids 64-128-256-512 and 32-64-128-256
        
        # Stem: 3 -> 40
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 40, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 -> 80 (2x downsample)
        # Use FractalBlock (n=2) for depth and feature mixing
        # Then downsample
        self.stage1 = nn.Sequential(
            FractalBlock(2, 40, 0.0),
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True),
            FractalBlock(2, 80, 0.0),
        )
        
        # Stage 2: 80 -> 160 (2x downsample)
        self.stage2 = nn.Sequential(
            FractalBlock(2, 80, 0.0),
            nn.Conv2d(80, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True),
            FractalBlock(2, 160, 0.0),
        )
        
        # Stage 3: 160 -> 320 (2x downsample)
        self.stage3 = nn.Sequential(
            FractalBlock(2, 160, 0.0),
            nn.Conv2d(160, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True),
            FractalBlock(2, 320, 0.0),
        )
        
        # Final refinement stage (no downsample)
        # Use a slightly deeper fractal block (n=3) for the final features
        self.stage4 = nn.Sequential(
            FractalBlock(3, 320, 0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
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