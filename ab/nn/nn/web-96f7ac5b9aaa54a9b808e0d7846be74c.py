import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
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

class FractalBlock(nn.Module):
    """
    Recursive fractal block inspired by Model 1.
    It creates a recursive structure where the block calls itself (left and right branches)
    to create deep, multi-scale feature extraction within a single layer.
    """
    def __init__(self, depth, channels, drop_prob=0.0):
        super(FractalBlock, self).__init__()
        self.depth = depth
        self.channels = channels

        # Base processing: Depthwise + Pointwise (Efficient)
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        if depth > 1:
            self.left = FractalBlock(depth - 1, channels, drop_prob)
            self.right = FractalBlock(depth - 1, channels, drop_prob)
            self.join = nn.Identity() # Simple sum/mean join
        else:
            self.left = None
            self.right = None
            self.join = None

        self.drop_path = DropPath(drop_prob)

    def forward(self, x):
        # Base path
        out = self.dw_conv(x)
        out = self.bn(out)
        out = self.act(out)
        out = self.pw_conv(out)
        out = self.bn(out)
        
        if self.depth > 1:
            # Recursive branches
            left_out = self.left(x)
            right_out = self.right(x)
            
            # Combine: Mean of branches + base path (residual-like)
            # We add the base processed output to the mean of the recursive branches
            # This creates a deep, multi-scale representation
            combined = (left_out + right_out) / 2.0
            out = out + combined
            
            # Apply drop path to the combined deep feature
            out = self.drop_path(out)
        else:
            # Base case: just the processed output
            out = self.drop_path(out)
            
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        in_channels = in_shape[1] if len(in_shape) > 1 else 3
        
        # Derive spatial size if needed, but we rely on AdaptiveAvgPool
        # Channel progression: 48, 96, 192 (avoiding 64-128-256-512)
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, spatial 32x32 -> 16x16
        # Uses FractalBlock depth 2 (creates deep hierarchy)
        self.stage1 = nn.Sequential(
            FractalBlock(2, 48, drop_prob=0.0),
            FractalBlock(2, 48, drop_prob=0.0),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, spatial 16x16 -> 8x8
        self.stage2 = nn.Sequential(
            FractalBlock(2, 96, drop_prob=0.0),
            FractalBlock(2, 96, drop_prob=0.0),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels, spatial 8x8 -> 4x4
        # Use depth 1 here to save params/compute, or keep 2?
        # 192 channels * 4x4 * 10 classes is small.
        # Let's use depth 1 for the last stage to focus on classification features.
        self.stage3 = nn.Sequential(
            FractalBlock(1, 192, drop_prob=0.0),
            FractalBlock(1, 192, drop_prob=0.0),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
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