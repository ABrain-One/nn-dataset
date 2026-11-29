import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

# --- MANDATORY FOR EVAL ENGINE ---
def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Helper: Stochastic Depth (DropPath) ---
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

# --- Core Block: Fractal Depthwise Block (Model 1 style) ---
class FractalDWBlock(nn.Module):
    """
    Recursive fractal block using depthwise separable convs.
    Base case (n=1): DW Conv -> BN -> SiLU -> PW Conv -> BN -> SiLU.
    Recursive case: Splits into Left and Right (serial) branches, processes them, and joins via average.
    """
    def __init__(self, n_columns: int, channels: int, drop_prob: float = 0.0):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Base processing unit: Depthwise Separable
        # We add BN and Activation explicitly for stability, unlike Model 1 which was a bit barebones in base
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        if self.n_columns > 1:
            self.left = FractalDWBlock(self.n_columns - 1, channels, drop_prob)
            self.right_1 = FractalDWBlock(self.n_columns - 1, channels, drop_prob)
            self.right_2 = FractalDWBlock(self.n_columns - 1, channels, drop_prob)
            # Simple averaging join, no params
            self.join = nn.Identity()
        else:
            self.left = None
            self.right_1 = None
            self.right_2 = None
            self.join = None

        self.drop_path = DropPath(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_columns == 1:
            out = self.conv_dw(x)
            out = self.bn_dw(out)
            out = self.act(out)
            out = self.conv_pw(out)
            out = self.bn_pw(out)
            out = self.act(out)
            return self.drop_path(out)
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        # Average the two branches
        out = (out_left + out_right) / 2.0
        return self.drop_path(out)

# --- Core Block: EfficientNet-like Bottleneck (Model 1/Design 1 style) ---
class EfficientBlock(nn.Module):
    """
    Depthwise Separable Convolution Block with residual connection and expansion.
    """
    def __init__(self, channels, expand_ratio=4, drop_path_prob=0.0):
        super(EfficientBlock, self).__init__()
        hidden_dim = int(channels * expand_ratio)
        
        # Expand
        self.expand = nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.act1 = nn.SiLU(inplace=True)
        
        # Depthwise
        self.depthwise = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.act2 = nn.SiLU(inplace=True)
        
        # Project
        self.project = nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.expand(x)
        out = self.bn1(out)
        out = self.act1(out)
        
        out = self.depthwise(out)
        out = self.bn2(out)
        out = self.act2(out)
        
        out = self.project(out)
        out = self.bn3(out)
        
        out = self.drop_path(out)
        out = out + identity
        return out

# --- Main Network ---
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        if len(in_shape) == 3:
            in_channels = in_shape[0]
        elif len(in_shape) == 4:
            in_channels = in_shape[1]
        else:
            in_channels = 3

        # Channel Progression: 48 -> 96 -> 192 -> 384
        # This matches the model to improve's channel counts to ensure fair comparison of structure,
        # but uses a mix of Fractal (Model 1) and Efficient (Design 1) blocks.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, 32x32 -> 16x16
        # Use Fractal Blocks (Model 1 style) for early features.
        # Depth 2 is a good balance.
        self.stage1 = nn.Sequential(
            FractalDWBlock(n_columns=2, channels=48, drop_prob=0.0),
            FractalDWBlock(n_columns=2, channels=48, drop_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(48, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, 16x16 -> 8x8
        # Use Efficient Blocks (Design 1 style) for mid-level features.
        # Expand ratio 4.
        self.stage2 = nn.Sequential(
            EfficientBlock(channels=96, expand_ratio=4, drop_path_prob=0.0),
            EfficientBlock(channels=96, expand_ratio=4, drop_path_prob=0.0),
            EfficientBlock(channels=96, expand_ratio=4, drop_path_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(96, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels, 8x8 -> 4x4
        # Use a mix? Let's stick to Efficient for stability at higher channels, 
        # but maybe add one Fractal for diversity? 
        # Actually, let's use Fractal Depth 3 here to leverage the recursive structure at high channels.
        # Fractal params scale with depth, but channels are fixed.
        # FractalDWBlock(3, 192) has 3*2 + 2*2 + ... = 12 base convs? 
        # Let's check param count. 
        # Base: DW(9*192) + PW(192*192) ~ 340k. 
        # Depth 2: 2*Depth1 + 2*Depth1 = 4*Base. ~1.3M.
        # Depth 3: 2*Depth2 + 2*Depth2 = 4*Depth2 = 16*Base. ~5.4M. Too many.
        # So Depth 2 Fractal at 192 channels is ~1.3M. 
        # Let's use 2 Fractal Depth 2 blocks.
        self.stage3 = nn.Sequential(
            FractalDWBlock(n_columns=2, channels=192, drop_prob=0.0),
            FractalDWBlock(n_columns=2, channels=192, drop_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(192, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384 channels, 4x4
        # Use Efficient Blocks for final refinement.
        self.stage4 = nn.Sequential(
            EfficientBlock(channels=384, expand_ratio=4, drop_path_prob=0.0),
            EfficientBlock(channels=384, expand_ratio=4, drop_path_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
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