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

class MultiBranchDilatedConv(nn.Module):
    """
    Multi-Branch Dilated Convolution (MBDC) from P2.
    Parallel branches with varying dilation rates (1, 2, 3) for multi-scale
    feature extraction. Each branch is a depthwise 3x3 conv with different dilation.
    Outputs are summed (as in P2's MRDC module).
    """
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        # Three parallel dilated depthwise convolutions
        self.dw_conv_d1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, dilation=1, groups=channels, bias=False)
        self.dw_conv_d2 = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False)
        self.dw_conv_d3 = nn.Conv2d(channels, channels, kernel_size=3, padding=3, dilation=3, groups=channels, bias=False)

    def forward(self, x):
        # Sum the multi-scale dilated features (P2: parallel branches with varying dilation rates)
        out = self.dw_conv_d1(x) + self.dw_conv_d2(x) + self.dw_conv_d3(x)
        return out

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block with Multi-Branch Dilated Convolution leaf.
    Base case: MBDC (3 dilated dw convs) -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Leaf: Multi-Branch Dilated Conv + BN + GELU + Pointwise Conv + BN
        self.mbdc = MultiBranchDilatedConv(channels)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            out = self.mbdc(x)
            out = self.bn1(out)
            out = self.act(out)
            out = self.pw_conv(out)
            out = self.bn2(out)
            return out
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class ContextExcitation(nn.Module):
    """
    Context Excitation (CE) module from P2: combines spatial attention (softmax-based)
    with channel recalibration. Replaces the SE block.
    Spatial attention: 1x1 conv -> softmax over spatial dims
    Channel attention: GAP -> FC -> GELU -> FC -> Sigmoid
    """
    def __init__(self, channels, reduction=8):
        super(ContextExcitation, self).__init__()
        self.reduction = max(1, channels // reduction)
        
        # Spatial attention: lightweight 1x1 conv + softmax
        self.spatial_conv = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        
        # Channel attention (recalibration)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, self.reduction),
            nn.GELU(),
            nn.Linear(self.reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        
        # Spatial attention: P2 "softmax-based spatial attention"
        spatial = self.spatial_conv(x)  # (B, 1, H, W)
        spatial = spatial.view(b, -1)  # (B, H*W)
        spatial = F.softmax(spatial, dim=1).view(b, 1, h, w)
        x = x * spatial
        
        # Channel recalibration
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        x = x * y
        
        return x

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Uses Context Excitation (CE) module from P2 instead of SE.
    """
    def __init__(self, channels, depth, ce_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        self.context_excite = ContextExcitation(channels, reduction=ce_reduction)

    def forward(self, x):
        out = self.branch(x)
        out = self.context_excite(out)
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 64
        # Stage 1: 64ch, 32x32 (3 FractalResBlock, depth 3)
        # Stage 2: 128ch, 16x16 (2 FractalResBlock, depth 2)
        # Stage 3: 256ch, 8x8 (2 FractalResBlock, depth 2)
        # Stage 4: 512ch, 4x4 (2 FractalResBlock, depth 1)
        #
        # Key changes from previous best (79.91%):
        # 1. MBDC leaf: 3 parallel dilated depthwise convs (d=1,2,3) replacing single 3x3 dw conv
        #    (P2: "parallel branches with varying dilation rates")
        # 2. Context Excitation replacing SE (P2: "softmax-based spatial attention and channel recalibration")
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
        # Global Context Aggregator head
        self.gca = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        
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
        
        b, c, h, w = x.size()
        x_pooled = x.mean(dim=[2, 3])
        context = self.gca(x_pooled).view(b, c, 1, 1)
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