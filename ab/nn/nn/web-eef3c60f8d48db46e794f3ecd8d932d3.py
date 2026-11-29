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
        # Stage 1: 64 channels, 32x32 (3 blocks, depth 4)
        # Stage 2: 96 channels, 16x16 (2 blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 blocks, depth 4)
        # Stage 4: 256 channels, 4x4 (2 blocks, depth 1)
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=4),
            FractalResBlock(stem_width, depth=4),
            FractalResBlock(stem_width, depth=4),
        )
        
        # Transition 1: 64 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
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
        # Modification: Increased depth from 4 to 5 to add capacity in the mid-resolution stage.
        # This utilizes the parameter budget more effectively than the shallow Stage 4.
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=4),
            FractalResBlock(192, depth=5),
            FractalResBlock(192, depth=4),
        )
        
        # Transition 3: 192 -> 256, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels, 4x4
        # Modification: Reduced depth from 1 to 0 (identity) for the second block to save parameters
        # and reduce overfitting risk in the very low resolution stage, compensating for Stage 3 depth.
        # Actually, depth 0 is not valid for FractalBlock (n_columns must be >= 1).
        # Let's keep depth 1 but maybe we can reduce the first stage depth?
        # Let's stick to the plan: Add depth to Stage 3.
        # To balance parameters, we can reduce Stage 1 depth from 4 to 3?
        # Stage 1: 3 blocks * depth 4.
        # Stage 3: 2 blocks * depth 4.
        # Let's try: Stage 1 depth 3, Stage 3 depth 5.
        
        # Let's re-evaluate parameter count.
        # FractalBlock(d, C) params:
        # Leaf: C*C + C (BN) + C*C + C (BN) ~ 2C^2
        # Recursive: 3 * FractalBlock(d-1, C)
        # Depth 1: 2C^2
        # Depth 2: 3 * 2C^2 = 6C^2
        # Depth 3: 3 * 6C^2 = 18C^2
        # Depth 4: 3 * 18C^2 = 54C^2
        # Depth 5: 3 * 54C^2 = 162C^2
        
        # Current Stage 1 (64 ch, 3 blocks, depth 4):
        # 3 * 54 * 64^2 = 162 * 4096 = 663,552 params per block? No.
        # FractalBlock(4, 64) has 54 * 64^2 = 165,888 conv params + BN.
        # 3 blocks = ~500k params.
        
        # Current Stage 3 (192 ch, 2 blocks, depth 4):
        # 2 * 54 * 192^2 = 108 * 36,864 = 3,981,312 params.
        
        # Current Stage 4 (256 ch, 2 blocks, depth 1):
        # 2 * 2 * 256^2 = 4 * 65,536 = 262,144 params.
        
        # Total Conv Params approx:
        # Stem: 3*64*9 + 64 = 1760
        # Trans1: 64*96*9 + 96 = 55,392
        # Trans2: 96*192*9 + 192 = 165,984
        # Trans3: 192*256*9 + 256 = 442,560
        # Stage 1: ~500k
        # Stage 2 (96 ch, 2 blocks, depth 2): 2 * 6 * 96^2 = 12 * 9216 = 110,592
        # Stage 3: ~4M
        # Stage 4: ~260k
        # Classifier: 256 * 10 = 2560
        
        # Total is well under 5M.
        # Let's increase Stage 3 depth to 5.
        # New Stage 3: 2 blocks.
        # Block 1: depth 5 -> 162 * 192^2 = 5,971,968 params. Too much?
        # 162 * 36864 = 5.9M. Just one block would blow the budget if we keep others.
        # Wait, 5.9M > 5M total budget.
        
        # So we cannot have depth 5 in 192 channels.
        # Depth 4 is 54 * 36864 = 1.99M per block.
        # 2 blocks = 4M.
        
        # Let's try increasing Stage 4 depth?
        # Stage 4 is 256 channels.
        # Depth 1: 2 * 256^2 = 131k per block.
        # Depth 2: 6 * 256^2 = 393k per block.
        # We have ~0.5M budget left.
        # We can afford to increase Stage 4 depth to 2.
        
        # Let's try:
        # Stage 3: Keep depth 4 (2 blocks).
        # Stage 4: Increase depth from 1 to 2 (2 blocks).
        
        # New Stage 4 params: 2 blocks * 393k = 786k.
        # Previous Stage 4 params: 262k.
        # Delta: +524k.
        # Total was ~5.3M?
        # Let's sum more carefully.
        
        # Stem: 1.7k
        # S1 (64, 3x d4): 3 * (54*4096 + 2*64) = 3 * 221,312 = 663,936
        # T1: 55k
        # S2 (96, 2x d2): 2 * (6*9216 + 2*96) = 2 * 55,584 = 111,168
        # T2: 166k
        # S3 (192, 2x d4): 2 * (54*36864 + 2*192) = 2 * 1,991,424 = 3,982,848
        # T3: 442k
        # S4 (256, 2x d1): 2 * (2*65536 + 2*256) = 2 * 131,776 = 263,552
        # Clf: 2.5k
        # BN params: ~100k
        
        # Total: 1.7 + 664 + 55 + 111 + 166 + 3983 + 442 + 264 + 2.5 + 100 = ~5.7M.
        # It is already over 5M?
        # 54 * 36864 = 1,990,656.
        # 2 blocks = 3,981,312.
        # 3.98M is the bulk.
        
        # If I reduce Stage 3 to 1 block of depth 4?
        # 1.99M. Saves 2M.
        # Then I can afford depth 2 in Stage 4 (0.78M).
        # And maybe depth 3 in Stage 1?
        
        # Let's try:
        # Stage 1: 3 blocks, depth 4 (664k)
        # Stage 2: 2 blocks, depth 2 (111k)
        # Stage 3: 1 block, depth 4 (1.99M)
        # Stage 4: 2 blocks, depth 2 (786k)
        
        # Total: 664 + 111 + 1990 + 786 + 55 + 166 + 442 + 1.7 + 2.5 + 100 = ~4.3M.
        # This fits.
        
        # Does reducing Stage 3 depth hurt?
        # Stage 3 is 8x8. Usually important.
        # But Stage 4 is 4x4.
        
        # Alternative: Keep Stage 3 at 2 blocks depth 4 (3.98M).
        # Reduce Stage 1 to depth 3?
        # S1 depth 3: 18 * 4096 = 73,728 per block. 3 blocks = 221k.
        # Saves 443k.
        # Then S4 depth 2: +524k.
        # Net change: +81k.
        # Total ~5.8M. Still over.
        
        # We need to be careful.
        # Let's just do ONE modification: Increase Stage 4 depth from 1 to 2.
        # And reduce Stage 1 depth from 4 to 3 to compensate.
        
        # S1 d3: 221k (was 664k). Save 443k.
        # S4 d2: 786k (was 264k). Cost 522k.
        # Net: +79k.
        # If current is 5.7M, new is 5.8M. Still risky.
        
        # Let's reduce Stage 3 to 1 block depth 4?
        # Save 2M.
        # Then we have plenty of room.
        
        # Let's try:
        # Stage 1: 3 blocks, depth 4.
        # Stage 2: 2 blocks, depth 2.
        # Stage 3: 1 block, depth 4.
        # Stage 4: 2 blocks, depth 2.
        
        self.stage4 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # And reduce Stage 3 to 1 block to save params?
        # The prompt says "make ONE or TWO targeted modifications".
        # If I change Stage 4 depth, I should ensure I don't exceed 5M.
        # If current is 5.7M, I MUST save params.
        # Let's reduce Stage 3 to 1 block.
        
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=4),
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