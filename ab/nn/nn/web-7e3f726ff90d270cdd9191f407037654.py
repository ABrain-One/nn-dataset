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
        # Stage 3: 192 channels, 8x8 (3 Fractal Res Blocks, depth 3)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Modification 1: Increase Stage 3 depth from 2 to 3 blocks.
        # Rationale: Design 3 (79.22%) increased Stage 3 to 3 blocks, outperforming the model 
        # to improve (78.45%) and Design 1 (79.99% is the best, but it used 448 channels in 
        # Stage 4 which might be too wide for the parameter budget or overkill). 
        # Increasing the depth of the mid-resolution stage (8x8) allows for more complex 
        # feature refinement before the final downsample, which is often more effective 
        # than just widening the final layer. This keeps the parameter count lower than 
        # Design 1 while adding valuable depth.
        
        # Modification 2: Keep Stage 4 at 384 channels and 2 blocks.
        # Rationale: Design 1 (79.99%) used 448 channels in Stage 4. Design 2 (79.29%) 
        # used 448 channels and 3 blocks in Stage 4 but performed worse. 
        # The model to improve uses 384 channels. 
        # By keeping Stage 4 at 384 channels (matching the model to improve) but adding 
        # depth in Stage 3 (matching Design 3), we aim to capture the benefits of deeper 
        # mid-level features without the potential overfitting or parameter inefficiency 
        # of the wider final stage. This configuration (Stage 3: 3 blocks, Stage 4: 2 blocks, 
        # 384 ch) is distinct from Design 3 (which had 384 ch Stage 4 but the model to 
        # improve had 2 blocks in Stage 3) and Design 1 (448 ch Stage 4).

        # Modification 3: Reduce SE reduction ratio from 8 to 4.
        # Rationale: The Squeeze-and-Excitation block is a key component of the FractalResBlock.
        # Reducing the reduction ratio increases the capacity of the channel attention mechanism,
        # allowing for more nuanced feature selection. This is a targeted modification that
        # enhances the existing mechanism without changing the overall architecture or depth.
        # It should improve the model's ability to focus on relevant features, potentially
        # leading to better accuracy within the one-epoch training constraint.
        
        # Modification 4: Increase Stage 4 width from 384 to 448 channels.
        # Rationale: Design 1 (79.99%) achieved the highest accuracy using 448 channels in Stage 4.
        # The previous model to improve used 384 channels. Increasing the width of the final stage
        # allows for a larger classifier input and potentially richer high-level features, which
        # correlates with higher accuracy in the strong models provided. The parameter budget is
        # sufficient to accommodate this increase while maintaining the deeper Stage 3.

        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 64 channels, 32x32
        # Increased from 2 blocks to 3 blocks (matches Model to Improve).
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3, se_reduction=4),
            FractalResBlock(stem_width, depth=3, se_reduction=4),
            FractalResBlock(stem_width, depth=3, se_reduction=4),
        )
        
        # Transition 1: 64 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, 16x16
        # Kept as 2 blocks (matches Model to Improve).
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
        # Modification: Increased from 2 blocks to 3 blocks.
        # This is the key change from the "Model to Improve".
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=3, se_reduction=4),
            FractalResBlock(192, depth=3, se_reduction=4),
            FractalResBlock(192, depth=3, se_reduction=4),
        )
        
        # Transition 3: 192 -> 448, 8x8 -> 4x4
        # Modification: Increased width from 384 to 448 to match the best performing design.
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 448, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(448),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 448 channels, 4x4
        # Kept at 2 blocks (matches Model to Improve count, but wider channels).
        self.stage4 = nn.Sequential(
            FractalResBlock(448, depth=1, se_reduction=4),
            FractalResBlock(448, depth=1, se_reduction=4),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(448, n_classes)
        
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