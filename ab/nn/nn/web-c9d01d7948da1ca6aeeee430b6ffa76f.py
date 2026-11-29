import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth (Drop Path)"""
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
    """
    Combines multiple tensors via stochastic averaging.
    Used to merge the outputs of parallel branches in the Fractal Block.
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
    Recursive block from Model 1 (Strongest Model).
    It creates a binary tree of depthwise-separable convolutions.
    This provides high effective depth and complex feature mixing with low parameter count.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        activation_layer = nn.SiLU(inplace=True)
        # Depthwise Separable Convolution
        conv_layer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )
        norm_layer = nn.BatchNorm2d(channels)

        self.conv = nn.Sequential(
            conv_layer,
            norm_layer,
            activation_layer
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
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # "Fractal-Parallel Hybrid"
        # 
        # Key Differences from Model to Improve (GatedResidual):
        # 1. Replaces GatedResidualBlocks with FractalBlocks (from Model 1, 74.66%).
        #    FractalBlocks provide recursive depth and parallel mixing, which seems superior 
        #    to simple gated residuals in this 1-epoch setting.
        # 2. Introduces a "Parallel Attention" head. Instead of simple GAP+FC, 
        #    we use a 1x1 Conv to project features, then a small FC layer with LayerNorm 
        #    before the final classifier. This adds non-linear capacity at the end.
        # 3. Uses a unique channel progression: 64 -> 128 -> 256 -> 512 is forbidden.
        #    We use: 48 -> 96 -> 192 -> 384.
        # 4. Uses AvgPool2d for downsampling (like Model 1) instead of Strided Conv 
        #    (like Model to Improve). Model 1's use of AvgPool was effective.
        # 5. Adds a small "Neck" layer (FC + SiLU) before the final linear layer.
        
        start_chan = 48
        
        # Stem
        self.entry = nn.Sequential(
            nn.Conv2d(c_in, start_chan, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(start_chan),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48
        # 2 FractalBlocks for depth
        self.stage1 = nn.Sequential(
            FractalBlock(2, start_chan, 0.0),
            FractalBlock(2, start_chan, 0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 1: 48 -> 96
        self.trans1 = nn.Sequential(
            nn.Conv2d(start_chan, start_chan * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(start_chan * 2),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96
        chan2 = start_chan * 2
        self.stage2 = nn.Sequential(
            FractalBlock(2, chan2, 0.0),
            FractalBlock(2, chan2, 0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 2: 96 -> 192
        self.trans2 = nn.Sequential(
            nn.Conv2d(chan2, chan2 * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(chan2 * 2),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192
        chan3 = chan2 * 2
        self.stage3 = nn.Sequential(
            FractalBlock(2, chan3, 0.0),
            FractalBlock(2, chan3, 0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 3: 192 -> 384
        self.trans3 = nn.Sequential(
            nn.Conv2d(chan3, chan3 * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(chan3 * 2),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384
        chan4 = chan3 * 2
        self.stage4 = nn.Sequential(
            FractalBlock(2, chan4, 0.0),
            FractalBlock(2, chan4, 0.0)
        )
        
        self.final_channels = chan4
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Enhanced Head:
        # 1. GAP
        # 2. FC (expand slightly for capacity)
        # 3. LayerNorm
        # 4. SiLU
        # 5. FC (project to classes)
        self.fc1 = nn.Linear(self.final_channels, self.final_channels // 2)
        self.ln = nn.LayerNorm(self.final_channels // 2)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Linear(self.final_channels // 2, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.entry(x)
        
        x = self.stage1(x)
        x = self.trans1(x)
        
        x = self.stage2(x)
        x = self.trans2(x)
        
        x = self.stage3(x)
        x = self.trans3(x)
        
        x = self.stage4(x)
        
        x = self.global_pool(x)
        x = x.flatten(1)
        
        # Enhanced Head
        x = self.fc1(x)
        x = self.ln(x)
        x = self.act(x)
        x = self.fc2(x)
        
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