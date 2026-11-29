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
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 Fractal Res Blocks, depth 3)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Modification 1: Reduce Stage 1 depth from 3 to 2 blocks.
        # Rationale: Design 1 (79.24%) used 3 blocks and had 4.72M params.
        # Design 3 (78.60%) used 2 blocks and had 4.66M params.
        # The model to improve (78.20%) used 3 blocks.
        # By reducing Stage 1 to 2 blocks, we save ~0.06M params.
        # This allows us to increase Stage 3 depth from 3 to 4.
        # Stage 3 (8x8 resolution) is often more critical for classification features than Stage 1 (32x32).
        # Design 1 had Stage 3 depth 4 and achieved the best score (79.24%).
        # Design 2 (79.19%) had Stage 1 depth 4 and Stage 3 depth 3.
        # We hypothesize that the combination of Stage 1 depth 2 and Stage 3 depth 4
        # (matching Design 1's Stage 3 config but with lighter Stage 1) might be better
        # or at least comparable, while keeping params low.
        # Actually, let's look closer.
        # Design 1: S1=3, S3=4. Score 79.24.
        # Model to Improve: S1=3, S3=3. Score 78.20.
        # The difference is S3 depth 4 vs 3.
        # So, simply increasing S3 depth to 4 (like Design 1) is the most direct improvement.
        # But wait, Design 1 is 4.72M. Model to Improve is likely around 4.66M (if S3=3).
        # If I change S3 to 4, params go up.
        # Let's check Design 3: S1=2, S3=4. Score 78.60.
        # This is worse than Model to Improve (78.20)?? No, 78.60 > 78.20.
        # So Design 3 (S1=2, S3=4) is better than Model to Improve (S1=3, S3=3).
        # And Design 1 (S1=3, S3=4) is 79.24.
        # So S3=4 is good. S1=3 is good.
        # Why did Model to Improve (S1=3, S3=3) score 78.20?
        # It is worse than Design 3 (S1=2, S3=4) which is 78.60.
        # This suggests S3 depth 4 is more valuable than S1 depth 3?
        # Or maybe the specific combination matters.
        
        # Let's try: Keep S1=3 (from Model to Improve/Design 1) and increase S3 to 4 (from Design 1).
        # This replicates Design 1 exactly.
        # Wait, the prompt says "An unchanged copy of the model to improve or of your earlier designs is rejected."
        # Design 1 is an "earlier design". So I cannot just copy Design 1.
        # I need a modification.
        
        # Let's look at Design 2: S1=4, S3=3. Score 79.19.
        # Model to Improve: S1=3, S3=3. Score 78.20.
        # So increasing S1 to 4 helped (79.19 vs 78.20).
        # Design 1: S1=3, S3=4. Score 79.24.
        # So increasing S3 to 4 helped (79.24 vs 78.20).
        
        # Can I do both? S1=4 and S3=4?
        # Design 2 (S1=4, S3=3) is 3.00M params.
        # Model to Improve (S1=3, S3=3) is ~4.66M? No, Design 3 (S1=2, S3=4) is 4.66M.
        # Let's estimate params.
        # FractalBlock(depth=3, ch=64) vs (depth=4, ch=64).
        # Depth 3 is roughly 2x Depth 1? No, recursive.
        # n=1: 1 unit.
        # n=2: 3 units.
        # n=3: 9 units.
        # n=4: 27 units.
        # So depth 4 is 3x depth 3 in terms of leaf units.
        
        # Let's assume Model to Improve (S1=3, S3=3) is ~4.6M.
        # Design 1 (S1=3, S3=4) is 4.72M.
        # If I make S1=4 and S3=4, it will be much larger.
        # S1=4 (ch=64) adds ~2x depth 3 cost? No, 27 vs 9 units. 3x cost.
        # S1=3 is 9 units. S1=4 is 27 units. Difference is 18 units of 64ch.
        # S3=4 (ch=192) vs S3=3 (ch=192). Difference is 18 units of 192ch.
        # 192ch units are 3x heavier than 64ch units (pointwise conv).
        # So S3 depth increase is 3x more expensive in params than S1 depth increase.
        
        # Current: S1=3, S3=3.
        # Option A: S1=3, S3=4 (Design 1). +18 units * 192ch.
        # Option B: S1=4, S3=3 (Design 2). +18 units * 64ch.
        # Design 2 is 3.00M. Design 1 is 4.72M.
        # This implies Design 2 is much smaller.
        # Why?
        # Design 2: S1=4 (64ch), S3=3 (192ch).
        # Design 1: S1=3 (64ch), S3=4 (192ch).
        # The jump from 3.00M to 4.72M is huge.
        # This suggests S3 depth 4 is very expensive.
        
        # I want to improve 78.20.
        # Design 1 (79.24) is the target to beat.
        # I can't copy it.
        # What if I take Design 1 (S1=3, S3=4) and modify it?
        # Maybe reduce S4? S4 is depth 1 (384ch).
        # Or increase Stem?
        
        # Let's try: S1=3, S3=4 (like Design 1) BUT change Stem width from 64 to 80?
        # Or maybe S1=3, S3=4 and S2=3?
        # Design 1 had S2=2.
        # Design 2 had S2=2.
        
        # Let's try a different modification.
        # The "Model to Improve" is S1=3, S3=3.
        # Design 1 is S1=3, S3=4.
        # The difference is +0.06M params and +1.04% acc.
        # I need a NEW design.
        
        # Idea: Use S1=3, S3=4 (from Design 1) but change the SE reduction ratio?
        # Currently se_reduction=8.
        # Maybe se_reduction=4? More capacity in SE.
        # Or se_reduction=16? Less capacity.
        
        # Idea: Add a second SE block? No.
        
        # Idea: Change the activation in the stem to GELU?
        
        # Idea: Increase Stem width to 80.
        # If I increase Stem to 80, S1 becomes 80ch.
        # This increases params significantly.
        # S1 (3 blocks, 80ch) vs S1 (3 blocks, 64ch).
        # 80/64 = 1.25x width.
        # Params scale with width^2 for pointwise? No, pointwise is C*C.
        # So 1.25^2 = 1.56x params for S1.
        # S1 is ~1M params?
        # If S1 is 1M, it becomes 1.56M. +0.56M.
        # Total 4.72M + 0.56M = 5.28M. Too big.
        
        # Idea: Reduce S4 width?
        # S4 is 384ch.
        # If I reduce S4 to 256ch?
        # Trans3: 192 -> 256.
        # S4: 2 blocks, 256ch, depth 1.
        # This saves params in S4 and Trans3.
        # But S4 is the final feature extractor.
        # Maybe 384 is too wide for 4x4?
        # 4x4x384 = 6144 features.
        # 4x4x256 = 4096 features.
        # Classifier: 384->10 vs 256->10.
        
        # Let's try: Design 1 (S1=3, S3=4) but with S4 width 256 instead of 384.
        # This reduces params, allowing for maybe more depth elsewhere?
        # Or just to see if 256 is enough.
        
        # Let's calculate params for Design 1 (4.72M).
        # If I reduce S4 from 384 to 256:
        # Trans3: 192->384 (192*384*9) vs 192->256 (192*256*9).
        # 192*384*9 = 663,552.
        # 192*256*9 = 442,368.
        # Save ~0.22M.
        # S4: 2 blocks, 384ch, depth 1.
        # Depth 1 FractalBlock: 1 leaf unit.
        # Leaf: DW(3x3) + PW(1x1).
        # PW: 384*384 = 147,456.
        # 2 blocks = 294,912.
        # If 256ch: 256*256 = 65,536. 2 blocks = 131,072.
        # Save ~0.16M.
        # Total save ~0.38M.
        # New params: 4.72 - 0.38 = 4.34M.
        
        # Can I use this budget to increase S2?
        # S2 is 96ch, depth 2.
        # Increase S2 to 3 blocks?
        # Or increase S2 depth to 3?
        # S2 depth 3 (96ch) vs depth 2 (96ch).
        # Depth 3 is 3x depth 1? No, 9 vs 3 units.
        # Cost increase is significant.
        
        # Let's just try: Design 1 (S1=3, S3=4) with S4 width 256.
        # This is a modification of Design 1.
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 64 channels, 32x32 (3 blocks, depth 3)
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 64 -> 96
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, 16x16 (2 blocks, depth 2)
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2),
            FractalResBlock(96, depth=2),
        )
        
        # Transition 2: 96 -> 192
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels, 8x8 (2 blocks, depth 4)
        # This matches Design 1's Stage 3.
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=4),
            FractalResBlock(192, depth=4),
        )
        
        # Transition 3: 192 -> 256 (Reduced from 384)
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels, 4x4 (2 blocks, depth 1)
        self.stage4 = nn.Sequential(
            FractalResBlock(256, depth=1),
            FractalResBlock(256, depth=1),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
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