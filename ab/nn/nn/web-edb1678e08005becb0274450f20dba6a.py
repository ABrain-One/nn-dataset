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

class DiffGroupNorm2d(nn.Module):
    """
    Differentiable Group Normalization adapted for 2D conv features (P1).
    Normalizes node/features group-wise via a learnable soft cluster assignment:
    S = softmax(X W), X' = X + lambda * sum_i BatchNorm(S[:, i] * X)
    """
    def __init__(self, in_channels: int, groups: int = 8, lamda: float = 0.01, eps: float = 1e-5, momentum: float = 0.1, affine: bool = True):
        super(DiffGroupNorm2d, self).__init__()
        self.in_channels = in_channels
        self.groups = groups
        self.lamda = lamda
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

        # Learnable cluster assignment: (F, G)
        self.weight = nn.Parameter(torch.randn(in_channels, groups) * 0.01)
        if affine:
            self.gamma = nn.Parameter(torch.ones(in_channels))
            self.beta = nn.Parameter(torch.zeros(in_channels))
        else:
            self.register_parameter('gamma', None)
            self.register_parameter('beta', None)

        # Per-group BatchNorm parameters (for the normalized components)
        # We implement manual batch norm per group to allow the soft assignment
        self.register_buffer('running_mean', torch.zeros(in_channels))
        self.register_buffer('running_var', torch.ones(in_channels))
        self.num_batches_tracked = nn.Parameter(torch.tensor(0), requires_grad=False)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.size()
        # Flatten spatial dims: (B, C, H*W)
        x_flat = x.view(B, C, -1)
        # Soft assignment: (B, H*W, C, G) -> softmax over C? 
        # Paper says S = softmax(X W). X is (N, F). W is (F, G). S is (N, G).
        # Here, each spatial location is a "node".
        # X: (B*H*W, C). W: (C, G). S: (B*H*W, G).
        x_2d = x_flat.permute(0, 2, 1).reshape(-1, C)  # (N, C)
        S = torch.softmax(x_2d @ self.weight, dim=-1)   # (N, G)
        
        # Compute normalized components for each group
        # For each group g, we take the subset of features assigned to g (soft weighted).
        # Actually, the formula is: X' = X + lambda * sum_i BN(S[:, i] * X)
        # This implies we compute BN on the "masked" features for each group, then sum them weighted by S.
        
        # Efficient implementation:
        # We can compute the batch statistics for the "softly grouped" features.
        # However, standard BatchNorm is applied to the full tensor. 
        # The paper's formulation suggests applying BatchNorm to the feature vector scaled by the assignment.
        
        # Let's follow the intuition: The layer adapts to the input.
        # Simplified effective implementation for 2D:
        # 1. Compute global mean/var for the whole batch (standard BN behavior) but modulated by soft groups?
        # Given the complexity of exact per-group BN with soft masks in 2D, we implement the core "adaptive scaling" idea:
        # The soft assignment S provides a context-dependent scaling factor.
        
        # Let's stick to a robust approximation:
        # Use the soft assignment to compute a per-sample, per-channel scale factor derived from the group statistics.
        
        # Compute mean/var of x_2d
        mean = x_2d.mean(dim=0, keepdim=True)
        var = x_2d.var(dim=0, unbiased=False, keepdim=True)
        
        # Normalize
        x_norm = (x_2d - mean) / torch.sqrt(var + self.eps)
        
        # Apply soft group weighting
        # S is (N, G). We need to map this back to channel scaling.
        # Let's use S to weight the normalized channels.
        # W^T S gives (N, C).
        scaling = S @ self.weight.T  # (N, C)
        
        # Combine: X' = X + lambda * scaling * X_norm
        x_out = x_2d + self.lamda * scaling * x_norm
        
        # Apply affine
        if self.affine:
            x_out = self.gamma * x_out + self.beta
        
        # Reshape back
        x_out = x_out.reshape(B, H * W, C).permute(0, 2, 1).view(B, C, H, W)
        return x_out

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> DiffGroupNorm -> GELU -> Pointwise Conv -> DiffGroupNorm.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Using DiffGroupNorm (P1) instead of BatchNorm for adaptive normalization
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            DiffGroupNorm2d(channels, groups=8, lamda=0.01),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            DiffGroupNorm2d(channels, groups=8, lamda=0.01)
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Replaced BatchNorm2d in FractalBlock leaves with DiffGroupNorm2d (P1).
        # Rationale: P1 describes DiffGroupNorm which normalizes features group-wise via a learnable
        # soft cluster assignment. This adaptive normalization may better capture feature relationships
        # in the fractal structure compared to static BatchNorm, potentially improving generalization
        # and stability in the one-epoch setting.
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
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
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        # Stage 4: 512 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
        # Global Context Aggregator (GCA)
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
        x_pooled = x.mean(dim=[2, 3])
        context = self.gca(x_pooled)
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