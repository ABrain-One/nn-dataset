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

class AttentionalFusionModule(nn.Module):
    """
    Lightweight Attentional Feature Fusion Module based on P2.
    Takes two feature maps of the same spatial size (but potentially different channels),
    aligns channels if necessary, and fuses them using an attention gate.
    """
    def __init__(self, in_ch1, in_ch2, out_ch):
        super().__init__()
        # Project both to out_ch
        self.proj1 = nn.Conv2d(in_ch1, out_ch, kernel_size=1, bias=False) if in_ch1 != out_ch else nn.Identity()
        self.proj2 = nn.Conv2d(in_ch2, out_ch, kernel_size=1, bias=False) if in_ch2 != out_ch else nn.Identity()
        
        # Attention Network: Global Avg Pool -> FC -> FC -> Sigmoid
        # We generate a single attention map for the fused features
        self.att_fc1 = nn.Linear(out_ch, out_ch // 8)
        self.att_fc2 = nn.Linear(out_ch // 8, out_ch)
        
    def forward(self, x1, x2):
        # Align channels
        f1 = self.proj1(x1)
        f2 = self.proj2(x2)
        
        # Summation as initial integration
        fused = f1 + f2
        
        # Generate Attention Map
        b, c, h, w = fused.size()
        # Global Average Pooling
        att = fused.mean(dim=[2, 3]) # (B, C)
        att = F.gelu(self.att_fc1(att))
        att = torch.sigmoid(self.att_fc2(att)) # (B, C)
        
        # Reshape and Apply
        att = att.view(b, c, 1, 1)
        fused = fused * att
        
        return fused

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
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
        
        # Multi-Scale Attentional Fusion Head
        # We fuse Stage 3 (8x8, 256ch) and Stage 4 (4x4, 512ch).
        # To fuse, we upsample Stage 4 to 8x8 and align channels to 256 for the fusion module.
        # Then we pool the fused 8x8 features.
        
        # Upsample Stage 4 features to match Stage 3 resolution (8x8)
        # Using bilinear interpolation in forward pass, but we need a learnable projection?
        # P2 suggests adaptive weights. Let's project Stage 4 to 256 channels first, then upsample.
        self.proj_s4 = nn.Conv2d(512, 256, kernel_size=1, bias=False)
        
        # Fusion Module: Inputs are 256ch (from S3) and 256ch (from S4 projected).
        # Output is 256ch fused features at 8x8 resolution.
        self.fusion = AttentionalFusionModule(256, 256, 256)
        
        # Classifier
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        
        # Capture Stage 3 features (8x8, 256ch)
        x_s3 = self.stage3(x)
        
        # Process Stage 4
        x_s4_in = self.trans3(x_s3)
        x_s4 = self.stage4(x_s4_in) # (B, 512, 4, 4)
        
        # Prepare features for fusion
        # Project Stage 4 to 256 channels
        x_s4_proj = self.proj_s4(x_s4) # (B, 256, 4, 4)
        
        # Upsample Stage 4 to 8x8
        x_s4_up = F.interpolate(x_s4_proj, size=(8, 8), mode='bilinear', align_corners=False)
        
        # Fuse Stage 3 (8x8) and Upsampled Stage 4 (8x8)
        # x_s3 is (B, 256, 8, 8)
        # x_s4_up is (B, 256, 8, 8)
        fused_features = self.fusion(x_s3, x_s4_up)
        
        # Global Average Pooling
        x = fused_features.mean(dim=[2, 3])
        
        # Classification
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