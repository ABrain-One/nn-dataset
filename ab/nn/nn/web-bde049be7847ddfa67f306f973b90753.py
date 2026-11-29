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

class ECA(nn.Module):
    """
    Efficient Channel Attention (ECA) module.
    Replaces the SE block's dimensionality reduction with a local cross-channel
    interaction via 1D convolution.
    """
    def __init__(self, channels, kernel_size=None):
        super(ECA, self).__init__()
        if kernel_size is None:
            # Adaptive kernel size selection as per ECA-Net paper
            # t = gamma(|D|)
            # For simplicity and efficiency, we use a fixed small kernel or adaptive logic.
            # The paper suggests: if D < 7, k=3; if 7 <= D < 14, k=5; if 14 <= D < 25, k=7; etc.
            # Let's implement the adaptive formula: k = 3 if C < 7, else 5 if C < 14, etc.
            # A common heuristic is k = 3 if C < 7, 5 if C < 14, 7 if C < 25, 9 if C < 50, 11 if C < 100, 15 if C < 200, 21 if C < 350, 25 if C < 600, 29 if C < 1000, 31 if C < 2000, 35 if C < 4000, 39 if C < 8000, 43 if C < 16000, 47 if C < 32000
            # Simplified adaptive logic for CIFAR widths (64, 128, 256, 512)
            if channels < 7:
                kernel_size = 3
            elif channels < 14:
                kernel_size = 5
            elif channels < 25:
                kernel_size = 7
            elif channels < 50:
                kernel_size = 9
            elif channels < 100:
                kernel_size = 11
            elif channels < 200:
                kernel_size = 15
            elif channels < 350:
                kernel_size = 21
            elif channels < 600:
                kernel_size = 25
            elif channels < 1000:
                kernel_size = 29
            elif channels < 2000:
                kernel_size = 31
            elif channels < 4000:
                kernel_size = 35
            elif channels < 8000:
                kernel_size = 39
            elif channels < 16000:
                kernel_size = 43
            else:
                kernel_size = 47
            
            # Ensure odd kernel size
            if kernel_size % 2 == 0:
                kernel_size += 1

        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.size()
        # Squeeze: Global Average Pooling
        y = x.mean(dim=(2, 3))  # (B, C)
        # Reshape for 1D conv: (B, 1, C)
        y = y.view(b, 1, c)
        # 1D Conv for local cross-channel interaction
        y = self.conv(y)
        # Sigmoid activation
        y = F.sigmoid(y)
        # Reshape back to (B, C, 1, 1)
        y = y.view(b, c, 1, 1)
        # Scale
        return x * y

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes ECA (Efficient Channel Attention) block for channel attention.
    """
    def __init__(self, channels, depth, eca_kernel=None):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # ECA Block
        self.eca = ECA(channels, kernel_size=eca_kernel)

    def forward(self, x):
        out = self.branch(x)
        # Apply ECA
        out = self.eca(out)
        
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
        
        # Key Modification: Replaced SE (Squeeze-and-Excitation) with ECA (Efficient Channel Attention).
        # Rationale: P2 (ECA-Net paper) demonstrates that avoiding dimensionality reduction
        # and using local cross-channel interaction via 1D convolution is more efficient and
        # effective than SE's FC layers. This reduces parameter count and computational cost
        # while maintaining or improving attention quality, which is beneficial for one-epoch training
        # where parameter efficiency and fast convergence are key.
        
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
        
        # NEW: Global Context Aggregator (GCA)
        # Replaces simple Global Average Pooling with a context-aware aggregation
        # that uses channel attention to weight the spatial features before pooling.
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
        
        # Global average pool after attention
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