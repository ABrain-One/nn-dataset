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

class InceptionDWConv2d(nn.Module):
    """
    Inception depthwise convolution from InceptionNeXt (P3, P4).
    Decomposes depthwise conv into 4 parallel branches along channel dimension:
    identity, 3x3 square, 1xK band, Kx1 band.
    """
    def __init__(self, in_channels, square_kernel_size=3, band_kernel_size=7, branch_ratio=0.125):
        super().__init__()
        gc = max(1, int(in_channels * branch_ratio))
        self.dwconv_hw = nn.Conv2d(gc, gc, square_kernel_size, padding=square_kernel_size // 2, groups=gc, bias=False)
        self.dwconv_w = nn.Conv2d(gc, gc, kernel_size=(1, band_kernel_size), padding=(0, band_kernel_size // 2), groups=gc, bias=False)
        self.dwconv_h = nn.Conv2d(gc, gc, kernel_size=(band_kernel_size, 1), padding=(band_kernel_size // 2, 0), groups=gc, bias=False)
        self.split_indexes = (in_channels - 3 * gc, gc, gc, gc)

    def forward(self, x):
        x_id, x_hw, x_w, x_h = torch.split(x, self.split_indexes, dim=1)
        return torch.cat((x_id, self.dwconv_hw(x_hw), self.dwconv_w(x_w), self.dwconv_h(x_h)), dim=1)

class InceptionNeXtLeaf(nn.Module):
    """
    InceptionNeXt block leaf: InceptionDWConv -> BN -> Pointwise(expand) -> GELU -> Pointwise(project) -> BN
    Follows the MetaNeXt/InceptionNeXt structure from P3.
    """
    def __init__(self, channels, band_kernel_size=7, mlp_ratio=4):
        super().__init__()
        self.dwconv = InceptionDWConv2d(channels, square_kernel_size=3, band_kernel_size=band_kernel_size, branch_ratio=0.125)
        self.norm = nn.BatchNorm2d(channels)
        hidden_dim = int(channels * mlp_ratio)
        self.pw_expand = nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pw_project = nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pw_expand(x)
        x = self.act(x)
        x = self.pw_project(x)
        x = self.norm2(x)
        return x

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: InceptionNeXt leaf (InceptionDWConv + BN + MLP + GELU + BN).
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, band_kernel_size: int = 7):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        self.conv = InceptionNeXtLeaf(channels, band_kernel_size=band_kernel_size, mlp_ratio=4)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, band_kernel_size)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, band_kernel_size)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, band_kernel_size)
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
    def __init__(self, channels, depth, se_reduction=8, band_kernel_size=7):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, band_kernel_size=band_kernel_size)
        self.drop_path = DropPath(0.0)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.branch(x)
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
        
        # Architecture (narrower widths to stay under 5M params with InceptionNeXt leaves):
        # Stem: 3 -> 32
        # Stage 1: 32 channels, 32x32 (2 Fractal Res Blocks, depth 2)
        # Stage 2: 64 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 128 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 256 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        #
        # Key change: InceptionNeXt leaf with InceptionDWConv (P3, P4)
        # - Identity + 3x3 + 1x7 + 7x1 parallel branches along channels
        # - Pointwise expansion (ratio 4) + GELU + projection
        # - Band kernel 7 (reduced from 11 for CIFAR-10's 32x32)
        # - Narrower widths (32/64/128/256) to stay under 5M params

        stem_width = 32
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 32 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=2, band_kernel_size=7),
            FractalResBlock(stem_width, depth=2, band_kernel_size=7),
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        
        # Stage 2: 64 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(64, depth=2, band_kernel_size=7),
            FractalResBlock(64, depth=2, band_kernel_size=7),
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 3: 128 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(128, depth=2, band_kernel_size=7),
            FractalResBlock(128, depth=2, band_kernel_size=7),
        )
        
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 4: 256 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(256, depth=1, band_kernel_size=7),
            FractalResBlock(256, depth=1, band_kernel_size=7),
        )
        
        # GCA head
        self.gca = nn.Sequential(
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 256),
            nn.Sigmoid()
        )
        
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
        
        # GCA: channel attention before pooling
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