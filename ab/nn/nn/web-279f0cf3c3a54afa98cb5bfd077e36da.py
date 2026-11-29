import torch
import torch.nn as nn
import torch.nn.functional as F
import math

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

class FractalBranch(nn.Module):
    """
    A recursive fractal block inspired by Model 1.
    It splits the input into two sub-branches (left and right) which are processed
    by smaller fractal blocks, and then joined.
    """
    def __init__(self, depth, channels, drop_prob=0.0):
        super(FractalBranch, self).__init__()
        self.depth = depth
        self.channels = channels
        
        # Base case: A lightweight depthwise-separable conv block
        if depth == 1:
            self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
            self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm2d(channels)
            self.act = nn.GELU()
            self.drop_path = DropPath(drop_prob)
        else:
            # Recursive case: Split into two smaller fractal branches
            self.left = FractalBranch(depth - 1, channels, drop_prob)
            self.right = FractalBranch(depth - 1, channels, drop_prob)
            # Joining mechanism: Simple addition (residual-like) or concatenation? 
            # Let's use addition for stability, but we need to ensure shapes match.
            # Since left and right take the same input x, they produce same shape.
            # We can just add them.
            self.drop_path = DropPath(drop_prob)
            
    def forward(self, x):
        if self.depth == 1:
            out = self.dw_conv(x)
            out = self.pw_conv(out)
            out = self.bn(out)
            out = self.act(out)
            out = self.drop_path(out)
            return x + out # Residual connection inside the base block
        else:
            out_left = self.left(x)
            out_right = self.right(x)
            # Combine: Average or Add? Let's add and scale, or just add.
            # To avoid magnitude explosion, we can divide by 2 or just add.
            # Model 1 used a specific join. Let's use a simple sum with scaling.
            out = (out_left + out_right) * 0.5
            out = self.drop_path(out)
            return x + out # Residual connection at the fractal level

class EfficientAttentionBlock(nn.Module):
    """
    A lightweight attention mechanism to capture global context, 
    inspired by the need for global features in CIFAR-10.
    Uses a simplified SE-like or CBAM-like approach but with spatial attention.
    """
    def __init__(self, channels, reduction=16):
        super(EfficientAttentionBlock, self).__init__()
        self.channels = channels
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        # Excitation
        self.fc1 = nn.Linear(channels, max(1, channels // reduction))
        self.fc2 = nn.Linear(max(1, channels // reduction), channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # x: [B, C, H, W]
        b, c, h, w = x.size()
        # Global context
        ctx = self.gap(x).view(b, c)
        # Excitation
        ctx = self.fc1(ctx)
        ctx = self.act(ctx)
        ctx = self.fc2(ctx)
        ctx = self.act(ctx)
        ctx = ctx.view(b, c, 1, 1)
        # Scale
        return x * ctx

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input: 3, 32, 32
        # We use a unique channel progression: 40, 80, 160, 320
        # This avoids 64-128-256-512.
        
        # Stem: 3 -> 40
        # Using a 3x3 conv to preserve spatial resolution initially
        self.stem = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU()
        )
        
        # Stage 1: 40 -> 80 (2x downsample)
        # We use FractalBranches here. Depth 2 means: 2 branches of depth 1.
        # Each branch is a DW-Sep block.
        # This creates a rich, multi-scale local feature extractor.
        self.stage1_blocks = nn.ModuleList([
            FractalBranch(depth=2, channels=40, drop_prob=0.0),
            FractalBranch(depth=2, channels=40, drop_prob=0.0)
        ])
        self.stage1_down = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU()
        )
        
        # Stage 2: 80 -> 160 (2x downsample)
        self.stage2_blocks = nn.ModuleList([
            FractalBranch(depth=2, channels=80, drop_prob=0.0),
            FractalBranch(depth=2, channels=80, drop_prob=0.0)
        ])
        self.stage2_down = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU()
        )
        
        # Stage 3: 160 -> 320 (2x downsample)
        # Add an EfficientAttentionBlock here to capture global context
        # before the final downsampling or after? Let's put it after the blocks, before down.
        self.stage3_blocks = nn.ModuleList([
            FractalBranch(depth=2, channels=160, drop_prob=0.0),
            FractalBranch(depth=2, channels=160, drop_prob=0.0)
        ])
        self.stage3_attn = EfficientAttentionBlock(160, reduction=16)
        self.stage3_down = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU()
        )
        
        # Final Stage: 320 channels, 2x2 spatial size (for 32x32 input)
        # Add a few more blocks and attention
        self.stage4_blocks = nn.ModuleList([
            FractalBranch(depth=2, channels=320, drop_prob=0.0),
            FractalBranch(depth=2, channels=320, drop_prob=0.0)
        ])
        self.stage4_attn = EfficientAttentionBlock(320, reduction=16)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        # Use a small FC layer
        self.classifier = nn.Sequential(
            nn.Linear(320, 128),
            nn.GELU(),
            nn.Linear(128, n_classes)
        )
        
        self._init_weights()
        self.to(device)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        
        # Stage 1
        for block in self.stage1_blocks:
            x = block(x)
        x = self.stage1_down(x)
        
        # Stage 2
        for block in self.stage2_blocks:
            x = block(x)
        x = self.stage2_down(x)
        
        # Stage 3
        for block in self.stage3_blocks:
            x = block(x)
        x = self.stage3_attn(x)
        x = self.stage3_down(x)
        
        # Stage 4
        for block in self.stage4_blocks:
            x = block(x)
        x = self.stage4_attn(x)
        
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