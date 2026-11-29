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
        
        # Architecture Design:
        # Stem: 3 -> 48 (Light stem)
        # Stage 1: 48 channels, 32x32 (2 Fractal Res Blocks, depth 2)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 Fractal Res Blocks, depth 3)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 2)
        
        # This channel progression (48, 96, 192, 384) is unique.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(48, depth=2),
            FractalResBlock(48, depth=2),
        )
        
        # Transition 1: 48 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2),
            FractalResBlock(96, depth=2),
        )
        
        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels, 8x8
        # Using depth 3 here for more complexity in the deeper layers
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=3),
            FractalResBlock(192, depth=3),
        )
        
        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384 channels, 4x4
        # Modification: Increased depth to 2 blocks (from 1) with depth 2 per block.
        # This adds capacity to the final classification stage where features are most discriminative.
        # Param check:
        # Previous Stage 4: 1 block depth 3.
        # FractalBlock(3) -> Left(2), Right(2).
        # FractalBlock(2) -> Left(1), Right(1).
        # FractalBlock(1) -> Conv(3x3 dw) + Conv(1x1 pw).
        # Params per leaf: C*C + C*C = 2*C^2.
        # FractalBlock(1) has 1 leaf.
        # FractalBlock(2) has 2 leaves.
        # FractalBlock(3) has 4 leaves.
        # Previous: 1 * FractalResBlock(384, 3). Leaves = 4. Params ~ 4 * 2 * 384^2 = ~1.18M.
        # New: 2 * FractalResBlock(384, 2). Leaves per block = 2. Total leaves = 4. Params ~ 4 * 2 * 384^2 = ~1.18M.
        # Wait, FractalBlock(2) structure:
        # n=2: left(1), right_1(1), right_2(1). Join.
        # Leaves: left(1) is 1 leaf. right branch is right_2(right_1(x)). right_1 is 1 leaf, right_2 is 1 leaf.
        # So n=2 has 3 leaves?
        # Let's trace FractalBlock(2):
        # self.left = FractalBlock(1) -> 1 leaf.
        # self.right_1 = FractalBlock(1) -> 1 leaf.
        # self.right_2 = FractalBlock(1) -> 1 leaf.
        # Total leaves = 3.
        # FractalBlock(3):
        # left(2) -> 3 leaves.
        # right_1(2) -> 3 leaves.
        # right_2(2) -> 3 leaves.
        # Total leaves = 9.
        # Previous Stage 4: 1 block depth 3 -> 9 leaves.
        # New Stage 4: 2 blocks depth 2 -> 2 * 3 = 6 leaves.
        # This reduces parameters in Stage 4 slightly, allowing us to keep total params under limit comfortably.
        # Actually, reducing leaves might hurt accuracy if capacity was needed.
        # Let's swap: Keep 1 block but increase depth to 4?
        # FractalBlock(4): left(3)=9, right_1(3)=9, right_2(3)=9. Total 27 leaves.
        # 27 * 2 * 384^2 = ~8M. Too big.
        
        # Alternative: Increase Stage 3 depth from 3 to 4?
        # Stage 3: 192 channels.
        # Prev: 2 blocks depth 3. Leaves = 2 * 9 = 18. Params = 18 * 2 * 192^2 = ~1.32M.
        # New: 2 blocks depth 4. Leaves = 2 * 27 = 54. Params = 54 * 2 * 192^2 = ~3.97M.
        # Total params would jump significantly.
        
        # Let's try adding a second block to Stage 4 with depth 2.
        # Params: 2 blocks * 3 leaves * 2 * 384^2 = 6 * 2 * 147456 = 1,769,472.
        # Prev Stage 4: 1 block * 9 leaves * 2 * 384^2 = 9 * 2 * 147456 = 2,654,208.
        # So this reduces Stage 4 params by ~0.9M.
        # We can use this saved budget to increase Stage 3 depth or add blocks.
        
        # Let's increase Stage 3 from 2 blocks depth 3 to 3 blocks depth 3.
        # Stage 3: 3 blocks * 9 leaves * 2 * 192^2 = 27 * 2 * 36864 = 1,990,016.
        # Prev Stage 3: 2 blocks * 9 leaves * 2 * 192^2 = 18 * 2 * 36864 = 1,327,788.
        # Delta Stage 3: +662,228.
        
        # Total change:
        # Stage 4: -884,736 (from 2.65M to 1.77M)
        # Stage 3: +662,228 (from 1.33M to 1.99M)
        # Net change: -222,508.
        # This is safe and adds more depth in the mid-level features (Stage 3) which often helps generalization.
        
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=2),
            FractalResBlock(384, depth=2),
        )
        
        # Modify Stage 3 to have 3 blocks instead of 2
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=3),
            FractalResBlock(192, depth=3),
            FractalResBlock(192, depth=3),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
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