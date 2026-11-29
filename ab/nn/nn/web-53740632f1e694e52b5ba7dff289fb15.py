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

class ChannelLayerNorm(nn.Module):
    """Layer normalization over the channel axis of (N, C, H, W) feature maps.
    ConvNeXt uses layer normalization (LN) instead of batch normalization,
    which is more compatible with modern transformer-style blocks (P1, P2).
    """
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        # x: (N, C, H, W)
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        x = x * self.gamma.view(1, -1, 1, 1) + self.beta.view(1, -1, 1, 1)
        return x

class GRN(nn.Module):
    """Global Response Normalization (GRN) from ConvNeXt V2 (P2, P4).
    A lightweight channel-wise response normalizer that co-designs with the
    network to boost accuracy. Applied on the expanded (channel-last) tensor.
    """
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        # x: (N, C, H, W)
        v = x.mean(dim=(-2, -1), keepdim=True)
        s = v.std(dim=1, keepdim=True, unbiased=False)
        x = (x - v) / torch.sqrt(s * s + self.eps)
        x = x * self.gamma + self.beta
        return x

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case (ConvNeXt-style leaf):
        Depthwise Conv -> LayerNorm -> 1x1 Conv(expand) -> GELU -> GRN -> 1x1 Conv(project).
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)
        mid = int(mlp_ratio * channels)

        # ConvNeXt-style leaf: depthwise conv, then LN, then expanded pointwise MLP with GELU + GRN.
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False),
            ChannelLayerNorm(channels),
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.GELU(),
            GRN(mid),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, mlp_ratio)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, mlp_ratio)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, mlp_ratio)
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
    Uses LayerScale (small-init per-channel gamma) on the branch output,
    following ConvNeXt's layer_scale_init_value practice (P2).
    """
    def __init__(self, channels, depth, mlp_ratio=4.0, layer_scale=1e-6):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, mlp_ratio=mlp_ratio)
        self.drop_path = DropPath(0.0)
        # LayerScale: small-init learnable per-channel gate for stable one-epoch training
        self.gamma = nn.Parameter(layer_scale * torch.ones(channels))

    def forward(self, x):
        out = self.branch(x)
        out = out * self.gamma.view(1, -1, 1, 1)
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10

        # Architecture:
        # Stem: 3 -> 64 (light stem, LN)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 128 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 192 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        #
        # Key modifications (all from ConvNeXt / ConvNeXt V2 pages):
        #  1) Replace BatchNorm2d in the leaf with channel-wise LayerNorm (P1, P2, P4).
        #  2) Replace the SE block with ConvNeXt-V2 Global Response Normalization (GRN) (P2).
        #  3) Use a ConvNeXt-style expanded MLP (mlp_ratio=4) with a 7x7 depthwise conv (P2).
        #  4) Add small-init LayerScale on the residual branch (P2).
        # Widths reduced vs the 79.91% model (64/96/128/192) to stay under 5M params
        # while the 4x expansion inside each leaf provides the capacity.

        stem_width = 64
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            ChannelLayerNorm(stem_width),
            nn.GELU()
        )

        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )

        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            ChannelLayerNorm(96),
            nn.GELU()
        )

        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2),
            FractalResBlock(96, depth=2),
        )

        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, bias=False),
            ChannelLayerNorm(128),
            nn.GELU()
        )

        self.stage3 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )

        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),
            ChannelLayerNorm(192),
            nn.GELU()
        )

        self.stage4 = nn.Sequential(
            FractalResBlock(192, depth=1),
            FractalResBlock(192, depth=1),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(192, n_classes)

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