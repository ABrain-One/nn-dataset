import torch
import torch.nn as nn
import torch.nn.functional as F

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

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class FractalBranch(nn.Module):
    """
    Recursive depthwise-separable processing block.
    Base case: Single depthwise conv + pointwise conv.
    Recursive case: Splits into Left and Right (sequential) branches, 
    averages them (DropPath), and then applies a final depthwise-separable block.
    """
    def __init__(self, depth, channels):
        super(FractalBranch, self).__init__()
        self.depth = depth
        self.channels = channels
        
        # The "leaf" processing unit: DW Conv -> BN -> SiLU -> PW Conv -> BN
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
        if depth > 1:
            # Recursively build the branches
            self.left = FractalBranch(depth - 1, channels)
            self.right = FractalBranch(depth - 1, channels)
            self.drop_path = DropPath(0.0)
        else:
            self.left = None
            self.right = None
            self.drop_path = nn.Identity()

    def forward(self, x):
        if self.depth > 1:
            out_left = self.left(x)
            out_right = self.right(x)
            # Average the recursive branches
            out = (out_left + out_right) / 2.0
            out = self.drop_path(out)
        else:
            out = x
        
        # Apply the leaf processing
        out = self.dw_conv(out)
        out = self.bn1(out)
        out = self.act(out)
        out = self.pw_conv(out)
        out = self.bn2(out)
        return out

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBranch.
    """
    def __init__(self, channels, depth):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBranch(depth, channels)
        self.drop_path = DropPath(0.0)
        self.se = SEBlock(channels, reduction=8)

    def forward(self, x):
        out = self.branch(x)
        out = self.se(out)
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input size
        # in_shape is usually (C, H, W) or (H, W, C)
        if len(in_shape) == 3:
            if in_shape[0] == 3:
                h, w = in_shape[1], in_shape[2]
            else:
                h, w = in_shape[0], in_shape[1]
        else:
            h, w = 32, 32

        # Architecture Design:
        # Stem: 3 -> 48
        # Stage 1: 48 (2x downsample)
        # Stage 2: 96 (2x downsample)
        # Stage 3: 192 (2x downsample)
        # Head: GAP -> FC
        
        # Using Fractal Depth 2 for all blocks to keep params low but structure complex.
        # Channel progression: 48 -> 96 -> 192.
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels
        # 2 Fractal Blocks, then downsample
        self.stage1 = nn.Sequential(
            FractalResBlock(48, depth=2),
            FractalResBlock(48, depth=2),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2),
            FractalResBlock(96, depth=2),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels
        # We do not downsample here to keep resolution high for CIFAR (32->16->8->8)
        # Actually, standard CIFAR is 32. 
        # Stem: 32x32
        # Stage 1 out: 16x16
        # Stage 2 out: 8x8
        # Stage 3: 8x8 (no downsample)
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=2),
            FractalResBlock(192, depth=2),
            FractalResBlock(192, depth=2),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(192, n_classes)
        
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