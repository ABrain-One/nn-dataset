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

class CoordinateAttention(nn.Module):
    """
    Coordinate Attention from P1/P2.
    Decomposes channel attention into two 1D pooling operations (height and width)
    to preserve spatial position information, which standard SE/2D pooling loses.
    
    Implementation details:
    1. Pool H and W separately to get (B, C, H, 1) and (B, C, 1, W).
    2. Transpose W-pool to (B, C, W, 1) and concatenate with H-pool along dim=2 to get (B, C, H+W, 1).
    3. Flatten spatial dimension to get (B, C*(H+W)).
    4. Apply a shared Linear layer (MLP) to reduce dimensionality.
    5. Split the output back into H and W parts.
    6. Apply separate Linear layers to get attention maps for H and W.
    """
    def __init__(self, channels, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        
        # Reduce dimensions for efficiency
        hidden = max(1, channels // reduction)
        
        # Shared MLP: Input is (B, C * (H+W)). 
        # Since H and W are fixed for a given stage, we can use a Linear layer.
        # However, to be safe and generic (in case of dynamic shapes, though CIFAR is static),
        # we use Conv2d on the (B, C, H+W, 1) tensor, which is equivalent to a Linear on the flattened spatial dim.
        # But the previous error was about channel mismatch.
        # Let's stick to the standard CA implementation which uses Conv2d on the concatenated tensor.
        
        # Input to conv: (B, C, H+W, 1)
        # Output of conv: (B, hidden, H+W, 1)
        self.conv = nn.Conv2d(channels, hidden, kernel_size=1)
        self.bn = nn.BatchNorm2d(hidden)
        self.act = nn.GELU()
        
        # Separate attention heads
        self.attn_h = nn.Conv2d(hidden, channels, kernel_size=1)
        self.attn_w = nn.Conv2d(hidden, channels, kernel_size=1)
        
        self._init_weights()

    def _init_weights(self):
        # Initialize Conv weights
        for m in [self.conv, self.attn_h, self.attn_w]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        # Initialize BN
        nn.init.constant_(self.bn.weight, 1)
        nn.init.constant_(self.bn.bias, 0)

    def forward(self, x):
        b, c, h, w = x.shape
        
        # 1D Pooling
        x_h = self.pool_h(x)  # (b, c, h, 1)
        x_w = self.pool_w(x)  # (b, c, 1, w)
        
        # Concatenate along width dimension (h)
        # x_h is (b, c, h, 1)
        # x_w is (b, c, 1, w) -> permute to (b, c, w, 1)
        x_w = x_w.permute(0, 1, 3, 2) # (b, c, w, 1)
        
        # Concatenate along spatial dimension (dim=2)
        # Result: (b, c, h+w, 1)
        z = torch.cat([x_h, x_w], dim=2)
        
        # Apply shared conv, bn, act
        z = self.conv(z)      # (b, hidden, h+w, 1)
        z = self.bn(z)
        z = self.act(z)
        
        # Split and apply attention
        attn_h = self.attn_h(z).sigmoid()  # (b, c, h+w, 1)
        attn_w = self.attn_w(z).sigmoid()  # (b, c, h+w, 1)
        
        # Slice back to original dimensions
        attn_h = attn_h[:, :, :h, :]  # (b, c, h, 1)
        attn_w = attn_w[:, :, h:, :].permute(0, 1, 3, 2)  # (b, c, 1, w)
        
        # Apply
        x = x * attn_h * attn_w
        return x

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Uses Coordinate Attention instead of SE to preserve spatial information.
    """
    def __init__(self, channels, depth, reduction=32):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # Coordinate Attention Block
        self.ca = CoordinateAttention(channels, reduction=reduction)

    def forward(self, x):
        out = self.branch(x)
        # Apply Coordinate Attention
        out = self.ca(out)
        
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
        
        # Key Modification: Replaced Squeeze-and-Excitation (SE) with Coordinate Attention (CA).
        # Rationale: SE uses 2D global average pooling which loses positional information.
        # CA (P1, P2) factorizes attention into 1D pooling along H and W, preserving
        # spatial context which is crucial for fine-grained classification like CIFAR-10.
        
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
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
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