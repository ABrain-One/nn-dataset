import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Helper Classes ---

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
    def __init__(self, drop_prob=0.):
        super().__init__()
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
    Joins a list of tensors via averaging.
    During training, it randomly drops some tensors (stochastic depth for branches).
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
    Recursive depthwise-separable block.
    Structure:
    If n_columns == 1:
        x -> DWConv(3x3) -> PWConv(1x1) -> BN -> SiLU
    If n_columns > 1:
        x -> Left (FractalBlock(n-1))
        x -> Right1 (FractalBlock(n-1)) -> Right2 (FractalBlock(n-1))
        Join(Left, Right2(Right1(x))) via FractalDropPath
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

        # Assemble Convolutional Sequence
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
        # We combine the FractalBlock (from Model 1, 74.66%) with a standard 
        # hierarchical channel progression.
        # 
        # Key differences from Model 1:
        # 1. Model 1 used 64 -> 128 -> 256. We use 48 -> 96 -> 192 -> 384.
        # 2. Model 1 used n_columns=3 (very deep recursion, 1+2+4+8... wait, 
        #    FractalBlock(3) -> Left(2), Right1(2)->Right2(2).
        #    Let's trace depth:
        #    n=1: 1 conv
        #    n=2: Left(1), Right(1->1). Total 3 convs.
        #    n=3: Left(2), Right(2->2). 
        #    Left(2) has 3 convs. Right(2) has 3 convs. 
        #    Total convs in n=3: 1 (base) + 3 (left) + 3 (right) = 7? 
        #    Actually, the base conv is always present.
        #    n=1: 1
        #    n=2: 1 (base) + 1 (left) + 2 (right seq) = 4? No.
        #    Let's look at Model 1 code:
        #    if n>1:
        #       left = FractalBlock(n-1)
        #       right_1 = FractalBlock(n-1)
        #       right_2 = FractalBlock(n-1)
        #    forward:
        #       out_left = left(x)
        #       out_right = right_2(right_1(x))
        #    
        #    For n=3:
        #    left is n=2.
        #    right_1 is n=2.
        #    right_2 is n=2.
        #    
        #    This is quite deep. Model 1 used n=3.
        #    My Design 1 used n=2.
        #    Let's try n=2 for efficiency but increase the number of stages/blocks.
        #    Or stick to n=2 but ensure we have enough capacity.
        #    
        #    To be distinct from Model 1 (which used 64-128-256 and n=3), 
        #    I will use n=2 FractalBlocks but with a 4-stage progression 
        #    (48, 96, 192, 384) to increase depth and resolution handling.
        #    
        #    Stages:
        #    Stem: 3 -> 48
        #    Stage 1: 48 (2 FractalBlocks) -> Pool -> 96
        #    Stage 2: 96 (2 FractalBlocks) -> Pool -> 192
        #    Stage 3: 192 (2 FractalBlocks) -> Pool -> 384
        #    Stage 4: 384 (2 FractalBlocks) -> GAP
        #    
        #    This creates a deeper network than Model 1 (which had 3 stages) 
        #    while keeping the fractal nature.
        
        start_chan = 48
        
        self.entry = nn.Sequential(
            nn.Conv2d(c_in, start_chan, kernel_size=3, padding=1),
            nn.BatchNorm2d(start_chan),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48
        self.stage1_blocks = nn.Sequential(
            FractalBlock(2, start_chan, 0.0),
            FractalBlock(2, start_chan, 0.0)
        )
        self.pool1 = nn.AvgPool2d(2)
        self.trans1 = nn.Sequential(
            nn.Conv2d(start_chan, start_chan * 2, kernel_size=1),
            nn.BatchNorm2d(start_chan * 2),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96
        chan2 = start_chan * 2
        self.stage2_blocks = nn.Sequential(
            FractalBlock(2, chan2, 0.0),
            FractalBlock(2, chan2, 0.0)
        )
        self.pool2 = nn.AvgPool2d(2)
        self.trans2 = nn.Sequential(
            nn.Conv2d(chan2, chan2 * 2, kernel_size=1),
            nn.BatchNorm2d(chan2 * 2),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192
        chan3 = chan2 * 2
        self.stage3_blocks = nn.Sequential(
            FractalBlock(2, chan3, 0.0),
            FractalBlock(2, chan3, 0.0)
        )
        self.pool3 = nn.AvgPool2d(2)
        self.trans3 = nn.Sequential(
            nn.Conv2d(chan3, chan3 * 2, kernel_size=1),
            nn.BatchNorm2d(chan3 * 2),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384
        chan4 = chan3 * 2
        self.stage4_blocks = nn.Sequential(
            FractalBlock(2, chan4, 0.0),
            FractalBlock(2, chan4, 0.0)
        )
        
        self.final_channels = chan4
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.fc = nn.Linear(self.final_channels, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.entry(x)
        
        x = self.stage1_blocks(x)
        x = self.pool1(x)
        x = self.trans1(x)
        
        x = self.stage2_blocks(x)
        x = self.pool2(x)
        x = self.trans2(x)
        
        x = self.stage3_blocks(x)
        x = self.pool3(x)
        x = self.trans3(x)
        
        x = self.stage4_blocks(x)
        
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