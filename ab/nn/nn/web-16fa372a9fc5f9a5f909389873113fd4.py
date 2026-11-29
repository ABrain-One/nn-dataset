import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)  

        activation_layer = nn.SiLU(inplace=True)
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
            self.join = DropPath(drop_prob=dropout_prob)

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
        # "Fractal-Branching Network"
        # 
        # 1. Core: Uses the FractalBlock from Model 1 (74.66%), which is the strongest model.
        #    This block uses depthwise-separable convs and a recursive branching structure (left/right).
        # 2. Channel Progression: 48 -> 96 -> 192 -> 384.
        #    This avoids the standard 64-128-256-512 progression.
        # 3. Depth: Uses n_columns=3 for FractalBlocks (like Model 1).
        # 4. Downsampling: Uses AvgPool2d (like Model 1) instead of strided convs or MaxPool.
        # 5. Head: GAP -> FC.
        #
        # Parameter Estimate:
        # Stem: ~4.5k
        # S1 (48): Fractal(3, 48) ~ 48*9 + 48*48 = 432 + 2304 = 2736 params per leaf.
        #    Fractal(3) has 7 leaves (1 left + 2 right branches, each with 2 sub-branches? No, n_columns=3 means 3 columns).
        #    Let's trace Fractal(3):
        #    Left: Fractal(2) -> Left: Fractal(1), Right: Fractal(1)+Fractal(1).
        #    Right: Fractal(2) -> Left: Fractal(1), Right: Fractal(1)+Fractal(1).
        #    Total leaves = 1 (left-left) + 2 (left-right) + 1 (right-left) + 2 (right-right) = 6 leaves?
        #    Wait, Fractal(1) is 1 conv. Fractal(2) has 3 leaves. Fractal(3) has 3 * Fractal(2) = 9 leaves?
        #    Let's check Model 1: n_columns=3.
        #    If n=1: 1 conv.
        #    If n=2: Left(n=1), Right(n=1, n=1). Total 3 convs.
        #    If n=3: Left(n=2), Right(n=2, n=2).
        #    Left(n=2) has 3 convs. Right(n=2) has 3 convs. Another Right(n=2) has 3 convs.
        #    Total convs = 3 + 3 + 3 = 9 convs.
        #    Each conv is DW(3x3) + PW(1x1).
        #    DW(3x3) on C channels: 9C params.
        #    PW(1x1) on C channels: C^2 params.
        #    Total per block: 9 * (9C + C^2).
        #    For C=48: 9 * (432 + 2304) = 9 * 2736 = 24,624.
        #    For C=96: 9 * (864 + 9216) = 9 * 10080 = 90,720.
        #    For C=192: 9 * (1728 + 36864) = 9 * 38592 = 347,328.
        #    For C=384: 9 * (3456 + 147456) = 9 * 150912 = 1,358,208.
        #    Total Fractal params: ~1.82M.
        #    Plus transition convs (1x1):
        #    48->96: 4608. 96->192: 18432. 192->384: 73728.
        #    Total ~ 1.92M. Well under 5M.

        start_chan = 48

        self.entry = nn.Sequential(
            nn.Conv2d(c_in, start_chan, kernel_size=3, padding=1),
            nn.BatchNorm2d(start_chan),
            nn.SiLU(inplace=True)
        )

        # Stage 1: 48
        self.stage1_block = FractalBlock(3, start_chan, 0.0)
        self.pool1 = nn.AvgPool2d(2)
        self.trans1 = nn.Sequential(
            nn.Conv2d(start_chan, start_chan * 2, kernel_size=1),
            nn.BatchNorm2d(start_chan * 2),
            nn.SiLU(inplace=True)
        )

        # Stage 2: 96
        chan2 = start_chan * 2
        self.stage2_block = FractalBlock(3, chan2, 0.0)
        self.pool2 = nn.AvgPool2d(2)
        self.trans2 = nn.Sequential(
            nn.Conv2d(chan2, chan2 * 2, kernel_size=1),
            nn.BatchNorm2d(chan2 * 2),
            nn.SiLU(inplace=True)
        )

        # Stage 3: 192
        chan3 = chan2 * 2
        self.stage3_block = FractalBlock(3, chan3, 0.0)
        self.pool3 = nn.AvgPool2d(2)
        self.trans3 = nn.Sequential(
            nn.Conv2d(chan3, chan3 * 2, kernel_size=1),
            nn.BatchNorm2d(chan3 * 2),
            nn.SiLU(inplace=True)
        )

        # Stage 4: 384
        chan4 = chan3 * 2
        self.stage4_block = FractalBlock(3, chan4, 0.0)

        self.final_channels = chan4
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.final_channels, n_classes)

        self.to(device)

    def forward(self, x):
        x = self.entry(x)
        
        x = self.stage1_block(x)
        x = self.pool1(x)
        x = self.trans1(x)
        
        x = self.stage2_block(x)
        x = self.pool2(x)
        x = self.trans2(x)
        
        x = self.stage3_block(x)
        x = self.pool3(x)
        x = self.trans3(x)
        
        x = self.stage4_block(x)
        
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.fc(x)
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