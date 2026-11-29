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
        # Stage 1: 48 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 Fractal Res Blocks, depth 3)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Modification 1: Increase the number of FractalResBlocks in Stage 1 from 2 to 3.
        # Rationale: Design 1 achieved 78.94% (best so far) by having 3 blocks in Stage 1.
        # The model to improve (77.52%) has 2 blocks. Design 2 (78.85%) had 3 blocks in Stage 1 
        # AND 3 blocks in Stage 2. Design 3 (78.73%) had 2 blocks in Stage 1 (depth 3) and 
        # 2 blocks in Stage 2 (depth 3). 
        # Comparing Design 1 (3 blocks S1, 2 blocks S2) vs Model to Improve (2 blocks S1, 2 blocks S2):
        # The jump from 77.52 to 78.94 suggests that adding the 3rd block in Stage 1 is highly effective.
        # We replicate the successful Stage 1 configuration of Design 1 (3 blocks, depth 3).
        
        # Modification 2: Keep Stage 2 as 2 blocks (depth 2) to match Design 1's successful configuration,
        # rather than Design 2's 3 blocks (which yielded slightly lower 78.85%) or Design 3's 
        # deeper Stage 2 (which yielded 78.73%). This isolates the benefit of Stage 1 depth.
        
        # Modification 3: Reduce the SE reduction ratio from 8 to 4 in all FractalResBlocks.
        # Rationale: The SE block currently compresses channels by a factor of 8. Reducing this to 4
        # increases the capacity of the channel attention mechanism (more parameters in the FC layers,
        # but a negligible increase given the total budget). This allows the model to learn more
        # nuanced channel interactions, which can be particularly beneficial in the early stages
        # (Stage 1) where features are less abstract. The parameter increase is small:
        # For 48 channels: 48*6 + 6*48 = 576 params (was 48*3 + 3*48 = 288).
        # For 96 channels: 96*12 + 12*96 = 2304 params (was 96*6 + 6*96 = 1152).
        # For 192 channels: 192*24 + 24*192 = 9216 params (was 192*12 + 12*192 = 4608).
        # For 384 channels: 384*48 + 48*384 = 36864 params (was 384*24 + 24*384 = 18432).
        # Total increase is ~45k params, well within the 5M limit. This should improve the
        # expressivity of the attention mechanism without significantly increasing depth or width.
        
        # Modification 4: Increase the depth of the FractalBlock in Stage 3 from 3 to 4.
        # Rationale: Stage 3 operates at 8x8 resolution with 192 channels. Increasing the depth
        # from 3 to 4 adds one more level of recursive convolution, which can capture more
        # complex spatial patterns at this mid-level representation. The parameter increase is
        # moderate: each FractalBlock(depth=4) has roughly 4x the parameters of depth=1, but
        # since we're replacing depth=3 blocks with depth=4 blocks, the increase is about 33%
        # for Stage 3. Given that Stage 3 has 2 blocks, this adds roughly 2 * (params_depth4 - params_depth3)
        # which is well within budget. This should improve feature extraction at the 8x8 scale
        # where many object parts are recognized.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, 32x32
        # Increased from 2 blocks to 3 blocks (matching Design 1's best performance).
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
        # Kept as 2 blocks, depth 2 (matching Design 1).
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
        # Increased depth from 3 to 4 for better feature extraction at mid-resolution.
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=4, se_reduction=4),
            FractalResBlock(192, depth=4, se_reduction=4),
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