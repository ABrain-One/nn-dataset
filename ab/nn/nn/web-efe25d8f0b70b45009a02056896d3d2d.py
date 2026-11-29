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

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block from Model 1.
    Base case: Depthwise Conv -> BN -> SiLU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with SiLU and BatchNorm
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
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

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes SE (Squeeze-and-Excitation) block for channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # SE Block
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.SiLU(inplace=True),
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
        
        # Architecture Design (Revised for Parameter Budget):
        # Previous model had 5,888,490 parameters.
        # To reduce parameters by ~900k, we reduce the depth of Stage 1 blocks from 5 to 3.
        # Stage 1 has 3 blocks. Each block with depth 5 has ~100k params (approx).
        # Reducing depth from 5 to 3 saves ~40k params per block * 3 blocks = ~120k.
        # This is not enough. We need to reduce depth further or reduce width.
        # Let's reduce depth of Stage 1 blocks from 5 to 2.
        # Depth 5 -> 2.
        # FractalBlock(depth=5) has 19 leaves. FractalBlock(depth=2) has 5 leaves.
        # Savings per block: 14 leaves * (9*C + 2C + C + 2C) approx.
        # For C=64: 14 * 14 * 64 = 12544 params per block.
        # 3 blocks * 12544 = 37632 params. Still not enough.
        
        # Let's look at Stage 3. Width 192. Depth 4.
        # FractalBlock(depth=4) has 13 leaves.
        # FractalBlock(depth=2) has 5 leaves.
        # Savings per block: 8 leaves * 14 * 192 = 21504 params.
        # 2 blocks * 21504 = 43008 params.
        
        # We need to save ~900k.
        # Let's reduce Stage 3 width from 192 to 128.
        # Stage 3: 2 blocks, width 192.
        # Params in Stage 3 (approx):
        # Trans2: 96*192*9 = 165k
        # Blocks: 2 * (FractalBlock(192, 4) + SE)
        # FractalBlock(192, 4) has 13 leaves.
        # Leaf params: 9*192 + 2*192 + 192*192 + 2*192 = 1728 + 384 + 36864 + 384 = 38960.
        # 13 * 38960 = 506k.
        # SE: 192*24 + 24*192 = 9216.
        # Total per block ~515k.
        # 2 blocks ~1030k.
        # Total Stage 3 + Trans2 ~1.2M.
        
        # If we reduce width to 128:
        # Trans2: 96*128*9 = 110k.
        # Leaf params: 9*128 + 2*128 + 128*128 + 2*128 = 1152 + 256 + 16384 + 256 = 18048.
        # 13 * 18048 = 234k.
        # SE: 128*16 + 16*128 = 4096.
        # Total per block ~238k.
        # 2 blocks ~476k.
        # Total Stage 3 + Trans2 ~586k.
        # Savings: ~600k.
        
        # We still need ~300k more.
        # Let's reduce Stage 4 width from 256 to 192.
        # Trans3: 192*256*9 = 442k -> 192*192*9 = 331k. Savings 111k.
        # Stage 4: 2 blocks, width 256.
        # FractalBlock(256, 1) has 1 leaf.
        # Leaf params: 9*256 + 2*256 + 256*256 + 2*256 = 2304 + 512 + 65536 + 512 = 68864.
        # SE: 256*32 + 32*256 = 16384.
        # Total per block ~85k.
        # 2 blocks ~170k.
        
        # If we reduce width to 192:
        # Trans3: 331k.
        # Leaf params: 9*192 + 2*192 + 192*192 + 2*192 = 1728 + 384 + 36864 + 384 = 39360.
        # SE: 192*24 + 24*192 = 9216.
        # Total per block ~48k.
        # 2 blocks ~96k.
        # Total Stage 4 + Trans3 ~427k.
        # Savings: ~145k.
        
        # Total savings: 600k (Stage 3) + 145k (Stage 4) = 745k.
        # Current: 5.89M. Target: 5.0M. Need 890k.
        # Close. Let's also reduce Stage 1 depth from 5 to 3.
        # Savings ~75k.
        # Total savings ~820k.
        # 5.89M - 0.82M = 5.07M. Still slightly over.
        
        # Let's reduce Stage 2 depth from 2 to 1.
        # Stage 2: 2 blocks, width 96.
        # FractalBlock(96, 2) has 5 leaves.
        # Leaf params: 9*96 + 2*96 + 96*96 + 2*96 = 864 + 192 + 9216 + 192 = 10464.
        # 5 * 10464 = 52320.
        # SE: 96*12 + 12*96 = 2304.
        # Total per block ~54k.
        # 2 blocks ~108k.
        
        # If depth 1:
        # FractalBlock(96, 1) has 1 leaf.
        # 1 * 10464 = 10464.
        # SE: 2304.
        # Total per block ~12k.
        # 2 blocks ~24k.
        # Savings: ~84k.
        
        # Total savings: 820k + 84k = 904k.
        # 5.89M - 0.90M = 4.99M.
        
        # So:
        # Stage 1: depth 3 (was 5)
        # Stage 2: depth 1 (was 2)
        # Stage 3: width 128 (was 192), depth 4
        # Stage 4: width 192 (was 256), depth 1
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 64 channels, 32x32
        # Reduced depth from 5 to 3 to save parameters.
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 64 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, 16x16
        # Reduced depth from 2 to 1 to save parameters.
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=1),
            FractalResBlock(96, depth=1),
        )
        
        # Transition 2: 96 -> 128, 16x16 -> 8x8
        # Reduced width from 192 to 128 to save parameters.
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels, 8x8
        # Reduced width from 192 to 128 to save parameters.
        self.stage3 = nn.Sequential(
            FractalResBlock(128, depth=4),
            FractalResBlock(128, depth=4),
        )
        
        # Transition 3: 128 -> 192, 8x8 -> 4x4
        # Reduced width from 256 to 192 to save parameters.
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 192 channels, 4x4
        # Reduced width from 256 to 192 to save parameters.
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