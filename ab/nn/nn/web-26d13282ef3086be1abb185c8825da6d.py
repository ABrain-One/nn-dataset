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

class ConvMixerLeaf(nn.Module):
    """
    ConvMixer-style leaf: 5x5 depthwise conv (spatial mixing) -> BN -> GELU -> 1x1 conv (channel mixing) -> BN -> GELU.
    From P1/P4: 'Depthwise convolutions, for mixing spatial locations of the images' with larger kernel sizes.
    """
    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.conv(x)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block with ConvMixer-style leaves.
    Base case: 5x5 Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN -> GELU (ConvMixer block).
    Recursive case: Splits into Left and Right branches, joins them with FractalDropPath.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, kernel_size: int = 5):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # ConvMixer-style leaf with larger kernel for better spatial mixing
        self.conv = ConvMixerLeaf(channels, kernel_size)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, kernel_size)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, kernel_size)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, kernel_size)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock with SE attention.
    """
    def __init__(self, channels, depth, se_reduction=8, kernel_size=5):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, kernel_size)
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

class ConvMixerBlock(nn.Module):
    """
    A standalone ConvMixer-style block: 5x5 depthwise -> BN -> GELU -> 1x1 -> BN -> GELU, with residual.
    From P1: 'x = layers.DepthwiseConv2D(kernel_size=kernel_size, padding="same")(x)'
    and 'x = layers.Conv2D(filters, kernel_size=1)(x)'
    """
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.GELU()
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act2 = nn.GELU()

    def forward(self, x):
        identity = x
        out = self.depthwise(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.pointwise(out)
        out = self.bn2(out)
        out = self.act2(out)
        return out + identity

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture: Fractal backbone with ConvMixer-style 5x5 depthwise leaves
        # Stem: 3 -> 64 (3x3 conv)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 2, kernel 5)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2, kernel 5)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2, kernel 5)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1, kernel 5)
        # Plus: 2 ConvMixer blocks at 32x32 and 16x16 resolutions for multi-scale spatial mixing
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32 with 5x5 depthwise ConvMixer leaves
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=2, kernel_size=5),
            FractalResBlock(stem_width, depth=2, kernel_size=5),
            FractalResBlock(stem_width, depth=2, kernel_size=5),
        )
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2, kernel_size=5),
            FractalResBlock(128, depth=2, kernel_size=5),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2, kernel_size=5),
            FractalResBlock(256, depth=2, kernel_size=5),
        )
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        # Stage 4: 512 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1, kernel_size=5),
            FractalResBlock(512, depth=1, kernel_size=5),
        )
        
        # Global Context Aggregator (GCA) head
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