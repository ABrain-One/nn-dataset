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
        # GELU chosen over SiLU for better gradient flow and stability (P1, P2)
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
        
        # Key Modification: Switched all activations from SiLU to GELU.
        # Rationale: P1 and P2 demonstrate that GELU offers superior performance
        # and stability compared to ReLU and other activations in CIFAR-10 tasks.
        # GELU's smoothness and differentiability aid in faster convergence,
        # which is critical for the one-epoch training constraint.
        
        # Width Adjustment: Increased widths slightly to compensate for any
        # potential capacity differences and to ensure robust feature extraction.
        # 64 -> 128 -> 256 -> 512. This maintains a standard 2x expansion ratio.
        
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
        
        # NEW: Multi-Scale Feature Aggregation Head
        # Replaces simple Global Average Pooling with a context-aware aggregation
        # that uses channel attention to weight the spatial features before pooling.
        # This is inspired by the "Global Context" blocks and attention mechanisms
        # that allow the model to focus on the most discriminative regions/channels.
        # The GCA computes channel attention weights from the global average pooled features,
        # then re-weights the feature map before final pooling and classification.
        
        # Multi-Scale Aggregation: Combine features from different stages
        # This allows the network to capture both fine-grained details (Stage 2)
        # and high-level semantics (Stage 4)
        self.head = nn.ModuleDict({
            'stage2_proj': nn.Sequential(
                nn.Conv2d(128, 512, kernel_size=1, bias=False),
                nn.BatchNorm2d(512),
                nn.GELU()
            ),
            'stage3_proj': nn.Sequential(
                nn.Conv2d(256, 512, kernel_size=1, bias=False),
                nn.BatchNorm2d(512),
                nn.GELU()
            ),
            'gca': nn.Sequential(
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Linear(128, 512),
                nn.Sigmoid()
            ),
            'fusion': nn.Sequential(
                nn.Linear(512 * 3, 512),
                nn.GELU(),
                nn.Linear(512, n_classes)
            )
        })
        
        self.to(device)

    def forward(self, x):
        # Capture intermediate features
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        feat_stage2 = x  # 128 channels, 16x16
        
        x = self.stage2(x)
        x = self.trans2(x)
        feat_stage3 = x  # 256 channels, 8x8
        
        x = self.stage3(x)
        x = self.trans3(x)
        feat_stage4 = x  # 512 channels, 4x4
        
        x = self.stage4(x)
        
        # Project all stages to 512 channels and same spatial size (4x4)
        s2 = self.head['stage2_proj'](feat_stage2)  # 512 channels, 16x16
        s2 = F.adaptive_avg_pool2d(s2, (4, 4))  # Downsample to 4x4
        
        s3 = self.head['stage3_proj'](feat_stage3)  # 512 channels, 8x8
        s3 = F.adaptive_avg_pool2d(s3, (4, 4))  # Downsample to 4x4
        
        s4 = x  # 512 channels, 4x4
        
        # Apply Global Context Attention to each stage
        b, c, h, w = s4.size()
        
        # Process s2
        s2_pooled = s2.mean(dim=[2, 3])
        s2_ctx = self.head['gca'](s2_pooled).view(b, c, 1, 1)
        s2 = s2 * s2_ctx
        s2 = s2.mean(dim=[2, 3])
        
        # Process s3
        s3_pooled = s3.mean(dim=[2, 3])
        s3_ctx = self.head['gca'](s3_pooled).view(b, c, 1, 1)
        s3 = s3 * s3_ctx
        s3 = s3.mean(dim=[2, 3])
        
        # Process s4
        s4_pooled = s4.mean(dim=[2, 3])
        s4_ctx = self.head['gca'](s4_pooled).view(b, c, 1, 1)
        s4 = s4 * s4_ctx
        s4 = s4.mean(dim=[2, 3])
        
        # Concatenate and classify
        x = torch.cat([s2, s3, s4], dim=1)  # (B, 1536)
        x = self.head['fusion'](x)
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