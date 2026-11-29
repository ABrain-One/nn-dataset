import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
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

class MBConvBlock(nn.Module):
    """
    MobileNetV2-like block with Squeeze-and-Excitation.
    Structure:
    1. Expand: 1x1 Conv -> BN -> SiLU
    2. Depthwise: 3x3 Conv (groups=C) -> BN -> SiLU
    3. Squeeze-Excite: GAP -> 1x1 Conv -> SiLU -> 1x1 Conv -> Sigmoid
    4. Project: 1x1 Conv -> BN
    5. Residual (if in_ch == out_ch and stride == 1)
    """
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0):
        super(MBConvBlock, self).__init__()
        self.use_residual = (in_ch == out_ch) and (stride == 1)
        
        # 1. Expand
        hidden_dim = int(in_ch * expand_ratio)
        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True)
        )
        
        # 2. Depthwise
        self.depthwise = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True)
        )
        
        # 3. Squeeze-Excite
        # Fixed: Use AdaptiveAvgPool2d to preserve spatial dimensions for broadcasting
        # The previous implementation flattened the tensor, breaking the spatial shape (H, W)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim, max(1, int(hidden_dim * se_ratio)), kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(1, int(hidden_dim * se_ratio)), hidden_dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # 4. Project
        self.project = nn.Sequential(
            nn.Conv2d(hidden_dim, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        self.drop_path = DropPath(drop_path_prob)
        
    def forward(self, x):
        input = x
        x = self.expand(x)
        x = self.depthwise(x)
        
        # Squeeze-Excite
        # se_out has shape (N, C, 1, 1), x has shape (N, C, H, W)
        # Broadcasting works correctly: (N, C, 1, 1) * (N, C, H, W) -> (N, C, H, W)
        se_out = self.se(x)
        x = x * se_out
        
        x = self.project(x)
        
        if self.use_residual:
            x = input + self.drop_path(x)
        else:
            x = self.drop_path(x)
            
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 48, 96, 192, 384 (avoiding 64-128-256-512)
        # This matches the model to improve's width strategy but uses different blocks.
        # We use MBConv blocks with SE, which are efficient and effective.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96 (2x downsample)
        # 2 blocks at 48, then downsample to 96, then 2 blocks at 96
        self.stage1 = nn.Sequential(
            MBConvBlock(48, 48, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(48, 48, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(48, 96, stride=2, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(96, 96, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(96, 96, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
        )
        
        # Stage 2: 96 -> 192 (2x downsample)
        self.stage2 = nn.Sequential(
            MBConvBlock(96, 96, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(96, 96, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(96, 192, stride=2, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(192, 192, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(192, 192, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
        )
        
        # Stage 3: 192 -> 384 (2x downsample)
        self.stage3 = nn.Sequential(
            MBConvBlock(192, 192, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(192, 192, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(192, 384, stride=2, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(384, 384, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
            MBConvBlock(384, 384, stride=1, expand_ratio=1, se_ratio=0.25, drop_path_prob=0.0),
        )
        
        # Global Pooling and Classifier
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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