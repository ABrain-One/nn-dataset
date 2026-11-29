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
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Modification 1: Change Stage 2 FractalResBlock depth from 2 to 3.
        # Rationale: Design 1 (78.94%) used depth 3 in Stage 1 and 2 in Stage 2.
        # Design 2 (78.85%) used depth 3 in Stage 1 and 2 in Stage 2 (but added a 3rd block).
        # The model to improve (77.52%) uses depth 3 in Stage 1 and 2 in Stage 2.
        # Wait, let's look at the parameter counts and accuracies again.
        # Design 1: 2.50M, 78.94%. Config: S1(3 blocks, d3), S2(2 blocks, d2), S3(2 blocks, d3), S4(2 blocks, d1).
        # Model to improve: 2.35M (approx), 77.52%. Config: S1(2 blocks, d3), S2(2 blocks, d2), S3(2 blocks, d3), S4(2 blocks, d1).
        # The difference is that Design 1 has 3 blocks in Stage 1, while Model to Improve has 2.
        # So Design 1 is better because of the extra block in Stage 1.
        # My previous attempt (Design 2) added a 3rd block to Stage 2 as well, dropping to 78.85%.
        # This suggests that adding depth/width to Stage 2 might not be as beneficial or might hurt due to overfitting/gradient issues in 1 epoch.
        #
        # Let's try a different targeted modification.
        # The model to improve has SE blocks with reduction 8.
        # Often, a wider SE bottleneck (reduction 4) or a different reduction can help.
        # Or, we can try increasing the width of the final stage (Stage 4) slightly? No, param budget.
        #
        # Let's look at the "Model 1" from the strong set. It uses FractalBlocks with depth 3.
        # The base case of FractalBlock in Model 1 is: Conv3x3(dw) -> BN -> SiLU -> Conv1x1 -> BN.
        # In our model, it is the same.
        #
        # What if we reduce the SE reduction ratio?
        # Currently se_reduction=8.
        # If we change it to 4, the SE block becomes larger (more params) but potentially more expressive.
        # Or if we change it to 16 (smaller, fewer params).
        #
        # Let's try increasing the number of blocks in Stage 1 to 3 (like Design 1) but keep everything else EXACTLY as the model to improve?
        # Wait, Design 1 IS the model to improve + 1 block in Stage 1.
        # Design 1: 78.94%.
        # Model to Improve: 77.52%.
        # So simply adding the 3rd block to Stage 1 should work. Why did I not just do that?
        # Ah, the prompt says "Make ONE or TWO targeted modifications... to the ARCHITECTURE of the model to improve".
        # Design 1 is a valid modification. But I am asked to generate a NEW design now.
        # If I just copy Design 1, it might be rejected as "unchanged copy of your earlier designs".
        # So I need to make a modification to Design 1, or a different modification to the base model.
        #
        # Let's try: Take Design 1 (best so far) and modify the SE reduction ratio from 8 to 4.
        # This increases the capacity of the attention mechanism.
        #
        # Alternative: Take Design 1 and increase the depth of the FractalBlocks in Stage 3 from 3 to 4?
        #
        # Let's try: Take the Model to Improve, and add the 3rd block to Stage 1 (making it like Design 1), AND change the SE reduction ratio from 8 to 4.
        # This is two modifications.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, 32x32
        # Modification 1: Add 3rd block (same as Design 1).
        self.stage1 = nn.Sequential(
            FractalResBlock(48, depth=3, se_reduction=4),
            FractalResBlock(48, depth=3, se_reduction=4),
            FractalResBlock(48, depth=3, se_reduction=4),
        )
        
        # Transition 1: 48 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, 16x16
        # Modification 2: Change SE reduction from 8 to 4.
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2, se_reduction=4),
            FractalResBlock(96, depth=2, se_reduction=4),
        )
        
        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=3, se_reduction=4),
            FractalResBlock(192, depth=3, se_reduction=4),
        )
        
        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1, se_reduction=4),
            FractalResBlock(384, depth=1, se_reduction=4),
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