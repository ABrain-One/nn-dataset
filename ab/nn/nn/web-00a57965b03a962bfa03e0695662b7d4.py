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
    Base case: ConvNeXt-style Inverted Bottleneck with LayerNorm.
    Structure: LayerNorm -> Depthwise 7x7 -> Expand 1x1 -> GELU -> Project 1x1 (Linear Bottleneck).
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, expand_ratio: int = 2):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)
        hidden_dim = int(channels * expand_ratio)

        # The "Leaf" processing unit
        # ConvNeXt Block: LayerNorm -> DW Conv -> MLP (Expand -> GELU -> Project)
        # Using LayerNorm (channel-wise) and 7x7 depthwise conv for larger receptive field.
        # Linear bottleneck: no activation after final projection.
        
        # LayerNorm expects input of shape (..., C). 
        # We will permute in forward.
        self.norm = nn.LayerNorm(channels)
        
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False)
        
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False)
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            # x: (B, C, H, W)
            # LayerNorm expects (N, W, C) or (N, C). We permute to (N, W, C) for LN, then back.
            b, c, h, w = x.size()
            # Permute to (B, H, W, C)
            x_norm = x.permute(0, 2, 3, 1) 
            # Apply LayerNorm
            x_norm = self.norm(x_norm)
            # Permute back to (B, C, H, W)
            x_norm = x_norm.permute(0, 3, 1, 2)
            
            x_out = self.dw_conv(x_norm)
            x_out = self.mlp(x_out)
            return x_out

        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Uses LayerScale (learned per-channel scale) and DropPath for regularization.
    """
    def __init__(self, channels, depth, expand_ratio=2, drop_path_prob=0.0):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, expand_ratio)
        self.drop_path = DropPath(drop_path_prob)
        
        # LayerScale: learned vector of shape (C,)
        # Initialized to 1e-6 as per ConvNeXt best practices
        self.gamma = nn.Parameter(torch.ones(channels) * 1e-6)

    def forward(self, x):
        out = self.branch(x)
        # Apply LayerScale
        b, c, h, w = out.size()
        out = out * self.gamma.view(1, c, 1, 1)
        
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64 (Patchify-like: 4x4 stride 4)
        # Stage 1: 64 channels, 8x8 (3 Fractal Res Blocks, depth 2)
        # Stage 2: 128 channels, 4x4 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 2x2 (2 Fractal Res Blocks, depth 1)
        
        # Key Modifications based on ConvNeXt (P2, P3):
        # 1. Patchify Stem: 4x4 stride 4 conv instead of 3x3 stride 1.
        #    Input 32x32 -> 8x8 immediately. This matches ViT/ConvNeXt efficiency.
        # 2. LayerNorm: Replaced BatchNorm with LayerNorm in the blocks.
        # 3. 7x7 Depthwise Conv: Larger receptive field per layer.
        # 4. Inverted Bottleneck: Expand -> GELU -> Project (Linear).
        # 5. LayerScale: Added learned per-channel scaling in residual path.
        
        # Widths: 64, 128, 256.
        # Depths: Reduced slightly to manage params with 7x7 convs and expansion.
        
        stem_width = 64
        
        # Patchify Stem: 4x4, stride 4
        # Note: LayerNorm here also needs permutation if applied to (B, C, H, W)
        # But for the stem, we can just use Conv + LayerNorm (permuted)
        self.stem_conv = nn.Conv2d(c_in, stem_width, kernel_size=4, stride=4, bias=False)
        self.stem_norm = nn.LayerNorm(stem_width)
        
        # Stage 1: 64 channels, 8x8
        # 3 blocks, depth 2 (recursive depth 2 means 3 leaves? No, depth=2 -> left(1), right(1,1) -> 3 leaves)
        # Let's stick to depth=1 or 2 to control params.
        # With expand_ratio=2, params per leaf ~ C*C + 2*C*(2C) = 5C^2.
        # C=64: ~20k params per leaf.
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=2, expand_ratio=2, drop_path_prob=0.0),
            FractalResBlock(stem_width, depth=2, expand_ratio=2, drop_path_prob=0.0),
            FractalResBlock(stem_width, depth=2, expand_ratio=2, drop_path_prob=0.0),
        )
        
        # Transition 1: 64 -> 128, 8x8 -> 4x4
        # Downsampling layer: 4x4 stride 2 conv
        self.trans1_conv = nn.Conv2d(stem_width, 128, kernel_size=4, stride=2, padding=1, bias=False)
        self.trans1_norm = nn.LayerNorm(128)
        
        # Stage 2: 128 channels, 4x4
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2, expand_ratio=2, drop_path_prob=0.0),
            FractalResBlock(128, depth=2, expand_ratio=2, drop_path_prob=0.0),
        )
        
        # Transition 2: 128 -> 256, 4x4 -> 2x2
        self.trans2_conv = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False)
        self.trans2_norm = nn.LayerNorm(256)
        
        # Stage 3: 256 channels, 2x2
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=1, expand_ratio=2, drop_path_prob=0.0),
            FractalResBlock(256, depth=1, expand_ratio=2, drop_path_prob=0.0),
        )
        
        # Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        # Stem
        x = self.stem_conv(x)
        b, c, h, w = x.size()
        x = x.permute(0, 2, 3, 1)
        x = self.stem_norm(x)
        x = x.permute(0, 3, 1, 2)
        
        x = self.stage1(x)
        
        # Transition 1
        x = self.trans1_conv(x)
        b, c, h, w = x.size()
        x = x.permute(0, 2, 3, 1)
        x = self.trans1_norm(x)
        x = x.permute(0, 3, 1, 2)
        
        x = self.stage2(x)
        
        # Transition 2
        x = self.trans2_conv(x)
        b, c, h, w = x.size()
        x = x.permute(0, 2, 3, 1)
        x = self.trans2_norm(x)
        x = x.permute(0, 3, 1, 2)
        
        x = self.stage3(x)
        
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