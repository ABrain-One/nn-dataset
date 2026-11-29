import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Helper Classes ---

class DropPath(nn.Module):
    """Stochastic Depth."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class FractalDropPath(nn.Module):
    """
    Specialized DropPath for Fractal blocks that handles a list of tensors.
    If drop_prob > 0, it randomly selects a subset of the branches to average.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        if n <= 1:
            return inputs[0]
        
        # If drop_prob is 0, just average
        if self.drop_prob == 0.0:
            return torch.stack(inputs).mean(dim=0)
            
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    n_columns=1: Standard Depthwise-Separable Conv (DW 3x3 + PW 1x1).
    n_columns>1: Recursively splits into Left and Right branches, 
    Right is a chain of two sub-fractals, joined via FractalDropPath.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float = 0.0):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)  

        # Base unit: Depthwise Separable Conv
        # This is efficient and provides local feature extraction.
        activation_layer = nn.SiLU(inplace=True)
        conv_layer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )
        norm_layer = nn.BatchNorm2d(channels)

        # Assemble Convolutional Sequence
        self.conv = nn.Sequential(
            conv_layer,
            norm_layer,
            activation_layer
        )

        if self.n_columns > 1:
            # Recursive structure
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            # Right side is a chain of two sub-blocks (depth 2 in this branch)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_columns == 1: 
            return self.conv(x)
        
        out_left = self.left(x)
        # Chain the right branches
        out_right_1 = self.right_1(x)
        out_right_2 = self.right_2(out_right_1)
        
        # Combine via FractalDropPath (averaging active branches)
        return self.join([out_left, out_right_2])

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device

        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Strategy:
        # 1. Use FractalBlocks (from Model 1) for high expressivity with parameter efficiency.
        # 2. Use a unique channel progression: 48 -> 96 -> 192 -> 384.
        # 3. Use AvgPool for downsampling (as in Model 1) to preserve spatial info better than MaxPool for small images.
        # 4. Insert a "Bottleneck" 1x1 conv between stages to mix channels before the next Fractal stage.
        # 5. Use a small FC head.

        start_chan = 48
        
        # Stem
        self.entry = nn.Sequential(
            nn.Conv2d(c_in, start_chan, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(start_chan),
            nn.SiLU(inplace=True)
        )

        # Stage 1: 48 channels
        # 2 FractalBlocks (depth 2 recursion)
        self.stage1_blocks = nn.ModuleList([
            FractalBlock(n_columns=2, channels=start_chan, dropout_prob=0.0),
            FractalBlock(n_columns=2, channels=start_chan, dropout_prob=0.0)
        ])
        
        # Transition 1: 48 -> 96, with AvgPool
        self.trans1 = nn.Sequential(
            nn.Conv2d(start_chan, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.AvgPool2d(2)
        )
        
        # Stage 2: 96 channels
        self.stage2_blocks = nn.ModuleList([
            FractalBlock(n_columns=2, channels=96, dropout_prob=0.0),
            FractalBlock(n_columns=2, channels=96, dropout_prob=0.0)
        ])
        
        # Transition 2: 96 -> 192, with AvgPool
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            nn.AvgPool2d(2)
        )
        
        # Stage 3: 192 channels
        self.stage3_blocks = nn.ModuleList([
            FractalBlock(n_columns=2, channels=192, dropout_prob=0.0),
            FractalBlock(n_columns=2, channels=192, dropout_prob=0.0)
        ])
        
        # Transition 3: 192 -> 384, with AvgPool
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
            nn.AvgPool2d(2)
        )
        
        # Final Stage: 384 channels
        # One deeper FractalBlock (depth 3) to increase capacity at the end
        self.final_block = FractalBlock(n_columns=3, channels=384, dropout_prob=0.0)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.entry(x)
        
        # Stage 1
        for block in self.stage1_blocks:
            x = block(x)
        x = self.trans1(x)
        
        # Stage 2
        for block in self.stage2_blocks:
            x = block(x)
        x = self.trans2(x)
        
        # Stage 3
        for block in self.stage3_blocks:
            x = block(x)
        x = self.trans3(x)
        
        # Final
        x = self.final_block(x)
        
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