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
    Coordinate Attention from P2 (pytorch-attention) and P3/P4 descriptions.
    Encodes position information into channel attention.
    """
    def __init__(self, in_channels, reduction=8):
        super(CoordinateAttention, self).__init__()
        self.reduction = max(1, in_channels // reduction)
        
        # We project to 2 * reduction_dim, then split into two halves for H and W
        # Input: (B, C, H, W)
        # AvgPool H: (B, C, 1, W) -> Flatten -> (B, C*W)
        # AvgPool W: (B, C, H, 1) -> Flatten -> (B, C*H)
        # Concat: (B, C*(H+W))
        # Conv 1x1: (B, 2*r, H+W)
        # GELU
        # Conv 1x1: (B, 2*C, H+W)
        # Split into two (B, C, H) and (B, C, W)
        # Sigmoid -> (B, C, H, 1) and (B, C, 1, W)
        # Multiply
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, self.reduction * 2, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(self.reduction * 2, in_channels * 2, kernel_size=1, bias=False)
        )

    def forward(self, x):
        b, c, h, w = x.size()
        
        # Global average pooling along H and W separately
        avg_pool_h = F.adaptive_avg_pool2d(x, (1, w))  # (B, C, 1, W)
        avg_pool_w = F.adaptive_avg_pool2d(x, (h, 1))  # (B, C, H, 1)
        
        # Rotate avg_pool_w so that H and W are concatenated in the last dimension
        # avg_pool_w is (B, C, H, 1). We want to treat it as a sequence of length H.
        # avg_pool_h is (B, C, 1, W). We want to treat it as a sequence of length W.
        # We can flatten the spatial dims and concatenate.
        
        # Reshape to (B, C, 1, W) and (B, C, H, 1)
        # To feed into 1x1 conv, we can just concatenate them along the last dimension after flattening?
        # Standard CA implementation:
        # x_h = F.adaptive_avg_pool2d(x, (1, w)) # B, C, 1, W
        # x_w = F.adaptive_avg_pool2d(x, (h, 1)) # B, C, H, 1
        # x_w = x_w.permute(0, 1, 3, 2) # B, C, 1, H
        # x = torch.cat([x_h, x_w], dim=3) # B, C, 1, H+W
        
        x_w = F.adaptive_avg_pool2d(x, (h, 1)) # (B, C, H, 1)
        x_w = x_w.permute(0, 1, 3, 2) # (B, C, 1, H)
        
        # x_h is already (B, C, 1, W)
        # Concatenate along W dimension (dim=3)
        x_cat = torch.cat([avg_pool_h, x_w], dim=3) # (B, C, 1, H+W)
        
        # Conv 1x1
        x_cat = self.conv(x_cat) # (B, 2C, 1, H+W)
        
        # Split into two
        x_h, x_w = x_cat.split(c, dim=1) # (B, C, 1, H+W) each? No, split along channel dim.
        # Wait, the conv output is (B, 2C, 1, H+W).
        # We need to split the channel dimension into two C-sized parts.
        # Then we need to split the spatial dimension (H+W) into H and W.
        
        # Actually, the standard implementation projects to 2*r, then to 2*C.
        # Then it splits the 2*C channels into two C channels.
        # Then it splits the spatial dimension (H+W) into H and W.
        
        # Let's follow the exact logic from the paper:
        # f(h) and f(w) are derived from the same projection.
        # The output of the second conv is (B, 2C, 1, H+W).
        # We split channels: (B, C, 1, H+W) and (B, C, 1, H+W).
        # Then we split the spatial dimension (H+W) into H and W.
        
        # My current x_cat is (B, C, 1, H+W).
        # The conv outputs (B, 2C, 1, H+W).
        
        # Let's re-verify the shape flow.
        # Input to conv: (B, C, 1, H+W)
        # Output of conv: (B, 2C, 1, H+W)
        
        # Split channels
        x_h_proj, x_w_proj = x_cat.split(c, dim=1) # Both (B, C, 1, H+W)
        
        # Now split spatial
        x_h = x_h_proj[:, :, :, :h] # (B, C, 1, H)
        x_w = x_w_proj[:, :, :, h:] # (B, C, 1, W)
        
        # Sigmoid
        x_h = torch.sigmoid(x_h) # (B, C, 1, H)
        x_w = torch.sigmoid(x_w) # (B, C, 1, W)
        
        # Multiply
        # x is (B, C, H, W)
        # x_h is (B, C, 1, H) -> need to permute to (B, C, H, 1)
        x_h = x_h.permute(0, 1, 3, 2) # (B, C, H, 1)
        # x_w is (B, C, 1, W)
        
        return x * x_h * x_w

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes Coordinate Attention (CA) for spatial-aware channel recalibration.
    """
    def __init__(self, channels, depth, ca_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        self.ca = CoordinateAttention(channels, reduction=ca_reduction)

    def forward(self, x):
        out = self.branch(x)
        out = self.ca(out)
        out = self.drop_path(out)
        return x + out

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
        
        # Global Context Aggregator (GCA)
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