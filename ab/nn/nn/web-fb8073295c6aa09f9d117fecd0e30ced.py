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
    Base case: Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with GELU and BatchNorm
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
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
    Uses GELU in the SE gating mechanism for smoother channel re-weighting.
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64 (Light stem with GELU)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # KEY MODIFICATION: Feature Pyramid Network (FPN) style multi-scale head.
        # Instead of using only the final 4x4 features, we capture features from
        # Stage 2 (16x16), Stage 3 (8x8), and Stage 4 (4x4).
        # We upsample the coarser features to the resolution of the finest captured
        # features (16x16) and fuse them via concatenation and a 1x1 convolution.
        # This allows the classifier to see both high-level semantic information
        # (from Stage 4) and spatial detail (from Stage 2), which is critical for
        # CIFAR-10 where objects are small but occupy significant spatial area.
        # This is inspired by the FPN paper (P2) which shows that combining
        # multi-scale features improves performance.
        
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
        
        # FPN-style Fusion Head
        # We project the 256-channel Stage 3 features (8x8) and 512-channel Stage 4 features (4x4)
        # to a common channel dimension (128) to match Stage 2, then upsample to 16x16.
        # Stage 2 is already 128 channels at 16x16.
        
        # Lateral connections (1x1 convs to reduce channels to 128)
        self.lateral3 = nn.Conv2d(256, 128, kernel_size=1, bias=False)
        self.lateral4 = nn.Conv2d(512, 128, kernel_size=1, bias=False)
        
        # Fusion: Concatenate Stage2 (16x16), Upsampled Stage3 (16x16), Upsampled Stage4 (16x16)
        # Total channels: 128 + 128 + 128 = 384
        # We use a 1x1 conv to fuse them back to 128 channels
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(384, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Global Context Aggregator (GCA) on the fused 128-channel feature map
        self.gca = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 128),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Linear(128, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        # Capture Stage 2 features (16x16, 128 channels)
        feat2 = x
        x = self.stage2(x)
        
        x = self.trans2(x)
        # Capture Stage 3 features (8x8, 256 channels)
        feat3 = x
        x = self.stage3(x)
        
        x = self.trans3(x)
        # Capture Stage 4 features (4x4, 512 channels)
        feat4 = x
        x = self.stage4(x)
        
        # FPN Fusion
        # Project to common channel dimension
        feat3_proj = self.lateral3(feat3) # (B, 128, 8, 8)
        feat4_proj = self.lateral4(feat4) # (B, 128, 4, 4)
        
        # Upsample to 16x16
        feat3_up = F.interpolate(feat3_proj, size=(16, 16), mode='bilinear', align_corners=False)
        feat4_up = F.interpolate(feat4_proj, size=(16, 16), mode='bilinear', align_corners=False)
        
        # Concatenate
        fused = torch.cat([feat2, feat3_up, feat4_up], dim=1) # (B, 384, 16, 16)
        
        # Fuse channels
        fused = self.fusion_conv(fused) # (B, 128, 16, 16)
        
        # Global Context Attention
        b, c, h, w = fused.size()
        x_pooled = fused.mean(dim=[2, 3]) # (B, C)
        context = self.gca(x_pooled) # (B, C)
        context = context.view(b, c, 1, 1)
        fused = fused * context
        
        # Global Average Pooling
        fused = fused.mean(dim=[2, 3])
        out = self.classifier(fused)
        return out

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