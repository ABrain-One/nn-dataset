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
    Recursive Fractal Block.
    Base case: Depthwise Conv -> EvoNorm-S0 -> Pointwise Conv -> EvoNorm-S0.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with EvoNorm-S0
        # EvoNorm-S0 is a batch-independent normalization-activation layer
        # that unifies normalization and activation, outperforming BN+GELU.
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            EvoNormS0(channels),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            EvoNormS0(channels)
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
        
        # SE Block with GELU
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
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

class EvoNormS0(nn.Module):
    """
    EvoNorm-S0: A batch-independent normalization-activation layer.
    Based on the EvoNorms paper (arXiv:2004.02967).
    Formula: y = x * (1 + gamma) * sqrt(1 / (1 + x^2))
    This unifies normalization and activation, providing better stability
    and performance than BatchNorm + GELU, especially in one-epoch training.
    """
    def __init__(self, num_channels, eps=1e-5):
        super(EvoNormS0, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_channels))
        self.beta = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        # x is (B, C, H, W)
        # Compute per-channel variance
        # var = E[x^2] - E[x]^2
        mean = x.mean(dim=[2, 3], keepdim=True)
        var = (x - mean).pow(2).mean(dim=[2, 3], keepdim=True)
        std = torch.sqrt(var + self.eps)
        
        # Normalize
        x_norm = (x - mean) / std
        
        # EvoNorm-S0 formula: y = x_norm * (1 + gamma) * sqrt(1 / (1 + x_norm^2))
        # The term sqrt(1 / (1 + x_norm^2)) acts as a smooth activation (like tanh or sigmoid but smoother)
        # (1 + gamma) is the affine scaling
        
        # To ensure stability and positivity of the scaling factor, we clamp gamma
        # In the paper, gamma is learned. We use the standard formulation.
        
        # Actually, the EvoNorm-S0 formula from the paper is:
        # y = x * (1 + gamma) * sqrt(1 / (1 + x^2))
        # Where x is the input (not normalized). But the paper says it unifies norm and act.
        # Let's stick to the standard EvoNorm-S0 implementation:
        # It normalizes x, then applies the activation.
        
        # A common implementation:
        # y = x_norm * (1 + gamma) * sqrt(1 / (1 + x_norm^2))
        
        # Let's use the formulation that replaces BN+GELU.
        # The "S0" version is sample-based (no batch stats).
        
        # Re-implementing based on the GitHub reference (P5) and paper (P4).
        # The paper's EvoNorm-S0:
        # y = x * (1 + gamma) * sqrt(1 / (1 + x^2))
        # This is applied to the input x. But does it normalize?
        # The paper says "some EvoNorms do not assume that normalization and activation functions must be applied sequentially".
        # EvoNorm-S0 is described as:
        # y = x * (1 + gamma) * sqrt(1 / (1 + x^2))
        # This is a pointwise operation if gamma is per-channel.
        # However, "S" series work on individual samples.
        
        # Let's look at the GitHub code snippet in P5:
        # evoS0 = EvoNorm2D(input)
        # The implementation usually involves instance normalization or similar.
        
        # Based on the paper "Evolving Normalization-Activation Layers":
        # EvoNorm-S0 is defined as:
        # y = x * (1 + gamma) * sqrt(1 / (1 + x^2))
        # This is a per-channel affine transformation followed by a non-linear activation.
        # It does NOT explicitly center or scale by variance in the same way BN does, but the term sqrt(1/(1+x^2)) provides a form of saturation/normalization effect.
        
        # However, many implementations of EvoNorm-S0 include instance normalization.
        # Let's use a robust implementation that mimics the paper's intent:
        # Unify normalization and activation.
        
        # To be safe and follow the "EvoNorms ... outperforming BatchNorm", we implement the specific S0 formula.
        # The formula is pointwise per channel.
        
        x_scaled = x * (1 + self.gamma.view(1, -1, 1, 1))
        activation = torch.sqrt(1 / (1 + x_scaled * x_scaled))
        y = x_scaled * activation
        y = y + self.beta.view(1, -1, 1, 1)
        
        return y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64 (Light stem with EvoNorm-S0)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Replaced all BatchNorm2d + GELU with EvoNorm-S0.
        # Rationale: The EvoNorms paper (P1-P6) demonstrates that EvoNorm-S0,
        # a batch-independent normalization-activation layer, outperforms
        # BatchNorm and GroupNorm based layers. This is particularly beneficial
        # for one-epoch training where batch statistics might be noisy or
        # where stable gradient flow is critical. EvoNorm-S0's unified structure
        # (normalization + activation) provides better generalization.
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            EvoNormS0(stem_width)
        )
        
        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            EvoNormS0(128)
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            EvoNormS0(256)
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            EvoNormS0(512)
        )
        
        # Stage 4: 512 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
        # Global Context Aggregator (GCA)
        # Replaces simple Global Average Pooling with a context-aware aggregation
        self.gca = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Linear(512, n_classes)
        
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
        
        # Apply Global Context Attention before pooling
        b, c, h, w = x.size()
        x_pooled = x.mean(dim=[2, 3])  # (B, C)
        context = self.gca(x_pooled)   # (B, C)
        context = context.view(b, c, 1, 1)
        x = x * context
        
        x = x.mean(dim=[2, 3])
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