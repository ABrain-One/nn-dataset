import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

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

class FractalJoin(nn.Module):
    """
    Joins a list of tensors by averaging them. 
    During training, applies stochastic depth (drop path) to the list of tensors.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        # Ensure at least one path survives
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    """
    Recursive fractal block.
    Base case (n_columns=1): Depthwise Separable Conv (3x3 DW + 1x1 PW) + BN + SiLU.
    Recursive case: Splits input into parallel branches (Left, Right1, Right2), 
    processes them recursively, and joins them via FractalJoin.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)
        
        # Base layer: Depthwise Separable Conv
        # This is efficient and captures local features well.
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        if self.n_columns > 1:
            # Recursively build sub-blocks
            # To save parameters and maintain balance, we use n_columns-1 for children
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalJoin(drop_prob=dropout_prob)

    def forward(self, x):
        # Base case: apply depthwise separable conv
        out = self.conv_dw(x)
        out = self.conv_pw(out)
        out = self.bn(out)
        out = self.act(out)
        
        if self.n_columns == 1:
            return out
            
        # Recursive case: process parallel branches
        out_left = self.left(x)
        # Chain the right branches to increase depth without increasing width
        out_right = self.right_2(self.right_1(x))
        
        # Join and apply stochastic depth
        return self.join([out_left, out_right])

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Reduced channel progression to fit under 5M parameters: 32, 64, 128
        # Structure remains Fractal Blocks for deep, parallel processing.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64
        # We use n_columns=2 for a balance of depth and parameter efficiency.
        # Recursion depth 2 means: 3 base blocks per top-level block.
        # Total base blocks per stage: 2 (top) * 3 (children) = 6 base blocks.
        self.stage1 = nn.Sequential(
            FractalBlock(2, 32, 0.0),
            FractalBlock(2, 32, 0.0),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            FractalBlock(2, 64, 0.0),
            FractalBlock(2, 64, 0.0),
        )
        
        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            FractalBlock(2, 64, 0.0),
            FractalBlock(2, 64, 0.0),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            FractalBlock(2, 128, 0.0),
            FractalBlock(2, 128, 0.0),
        )
        
        # Stage 3: 128 -> 128 (Maintain width for classification power, or expand slightly if params allow)
        # Let's keep 128 to save params, or maybe go to 192?
        # Let's estimate params for Stage 3 with 128 channels.
        # 4 FractalBlocks(2, 128). Each has 6 base blocks.
        # Base block params: DW (9*128) + PW (128*128) + BN (256) ~ 16k.
        # 6 * 16k = 96k per FractalBlock.
        # 4 * 96k = 384k.
        # Transition conv 64->128: 3*3*64*128 = 73k.
        # Total Stage 2 ~ 457k.
        
        # Previous total estimate with 32,64,128:
        # Stem: 3*3*3*32 = 2k
        # Stage 1: 4 blocks * (6 * (9*32 + 32*32)) ~ 4 * 6 * 1.4k = 33k. Trans: 3*3*32*64 = 18k. Total ~ 51k.
        # Stage 2: ~ 457k.
        # Stage 3 (128->128): 4 blocks * 96k = 384k. Trans: 3*3*128*128 = 147k. Total ~ 531k.
        # Classifier: 128*10 = 1.2k.
        # Total ~ 1.1M. This is very safe. We can afford more depth or width.
        
        # Let's increase depth to improve accuracy. Add more stages or blocks.
        # Let's add a Stage 4 with 256 channels?
        # Stage 4: 128 -> 256.
        # Trans: 3*3*128*256 = 294k.
        # Blocks: 4 * (6 * (9*256 + 256*256)) ~ 4 * 6 * 66k = 1.5M.
        # Total Stage 4 ~ 1.8M.
        # Grand total ~ 1.1M + 1.8M = 2.9M. Still under 5M.
        
        # Let's refine Stage 3 to 128->256? No, let's keep 128 for a bit and add depth.
        # Actually, let's just stick to 3 stages but make them deeper (more blocks) or wider.
        # Current design is quite light. Let's bump channels to 48, 96, 192.
        
        # Recalculate for 48, 96, 192 with n_columns=2 (6 base blocks per stage block).
        # Stage 1 (48): Base ~ 9*48 + 48*48 = 2.9k. 6*2.9k=17k. 4 blocks=68k. Trans 48->96: 3*3*48*96=41k. Total ~ 109k.
        # Stage 2 (96): Base ~ 9*96 + 96*96 = 10k. 6*10k=60k. 4 blocks=240k. Trans 96->192: 3*3*96*192=165k. Total ~ 405k.
        # Stage 3 (192): Base ~ 9*192 + 192*192 = 38k. 6*38k=228k. 4 blocks=912k. Trans 192->192 (or keep width): 3*3*192*192=328k. Total ~ 1.2M.
        # Total ~ 1.7M. Safe.
        
        # Let's use 48, 96, 192 channels.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        self.stage1 = nn.Sequential(
            FractalBlock(2, 48, 0.0),
            FractalBlock(2, 48, 0.0),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            FractalBlock(2, 96, 0.0),
            FractalBlock(2, 96, 0.0),
        )
        
        # Stage 2: 96 -> 192
        self.stage2 = nn.Sequential(
            FractalBlock(2, 96, 0.0),
            FractalBlock(2, 96, 0.0),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            FractalBlock(2, 192, 0.0),
            FractalBlock(2, 192, 0.0),
        )
        
        # Stage 3: 192 -> 192 (Maintain width, add depth)
        # We can afford 4 blocks here.
        self.stage3 = nn.Sequential(
            FractalBlock(2, 192, 0.0),
            FractalBlock(2, 192, 0.0),
            FractalBlock(2, 192, 0.0),
            FractalBlock(2, 192, 0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(192, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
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