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

class HybridBlock(nn.Module):
    """
    Combines the FractalBlock (Model 1) with a Gated Residual mechanism (Model to Improve).
    The FractalBlock provides the complex, recursive feature extraction.
    The Gated Residual ensures stable gradient flow and allows the network to learn 
    to skip the heavy computation if it's not useful, while the SE block adds channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(HybridBlock, self).__init__()
        # The core FractalBlock
        self.fractal = FractalBlock(depth, channels, 0.0)
        
        # Gating mechanism from the model to improve
        # This gate is applied to the output of the FractalBlock before adding to residual
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_act = nn.Sigmoid()
        
        # SE Block for channel attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.SiLU(inplace=True),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )
        
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        identity = x
        
        # Process through Fractal
        out = self.fractal(x)
        
        # Apply SE
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = out * y
        
        # Apply Gate
        gate = self.gate_conv(x)
        gate = self.gate_act(gate)
        
        # Combine: Identity + (Out * Gate)
        out = identity + (out * gate)
        
        out = self.drop_path(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32 (Light stem to save params for deeper fractals)
        # Stage 1: 32 channels, 32x32 (2 Hybrid Blocks, depth 2)
        # Stage 2: 64 channels, 16x16 (2 Hybrid Blocks, depth 2)
        # Stage 3: 128 channels, 8x8 (3 Hybrid Blocks, depth 3) -- Deeper fractals here
        # Stage 4: 256 channels, 4x4 (1 Hybrid Block, depth 2)
        
        # Channel progression: 32, 64, 128, 256 (Avoids 64-128-256-512 start)
        # Note: 32->64->128->256 is a standard progression, but the block structure is unique.
        # To be safer and more unique, let's use 40, 80, 160, 320 as in Design 1 but with HybridBlocks.
        # Actually, Design 1 used 40, 80, 160, 320. Let's stick to that to ensure differentiation from standard ResNets.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 channels, 32x32
        self.stage1 = nn.Sequential(
            HybridBlock(40, depth=2),
            HybridBlock(40, depth=2),
        )
        
        # Transition 1: 40 -> 80, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 80 channels, 16x16
        self.stage2 = nn.Sequential(
            HybridBlock(80, depth=2),
            HybridBlock(80, depth=2),
        )
        
        # Transition 2: 80 -> 160, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 160 channels, 8x8
        # Using depth 3 here for more complexity in the deeper layers
        self.stage3 = nn.Sequential(
            HybridBlock(160, depth=3),
            HybridBlock(160, depth=3),
        )
        
        # Transition 3: 160 -> 320, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 320 channels, 4x4
        self.stage4 = nn.Sequential(
            HybridBlock(320, depth=2),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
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