import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth"""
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

class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt Block:
    1. Depthwise Conv (7x7)
    2. LayerNorm (on flattened channels)
    3. GELU
    4. Pointwise Conv (1x1)
    5. Residual connection with DropPath
    """
    def __init__(self, dim, drop_path_prob=0.0):
        super(ConvNeXtBlock, self).__init__()
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=True)
        self.norm = nn.LayerNorm(dim)
        self.pw_conv = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        shortcut = x
        # Depthwise
        x = self.dw_conv(x)
        # LayerNorm expects (N, H, W, C)
        x = x.permute(0, 2, 3, 1) 
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        
        # Pointwise
        x = self.pw_conv(x.permute(0, 2, 3, 1))
        x = x.permute(0, 3, 1, 2)
        x = self.act(x)
        
        x = self.drop_path(x)
        x = x + shortcut
        return x

class SqueezeExcite(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention.
    """
    def __init__(self, channels, reduction=8):
        super(SqueezeExcite, self).__init__()
        hidden_dim = max(channels // reduction, 16)
        self.fc1 = nn.Linear(channels, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        b, c, h, w = x.shape
        y = x.mean(dim=(2, 3))
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        y = torch.sigmoid(y)
        y = y.view(b, c, 1, 1)
        return x * y

class HybridBlock(nn.Module):
    """
    A block that combines ConvNeXt (large kernel) and SE attention.
    We use a bottleneck structure:
    1. Expand (1x1)
    2. Depthwise (7x7)
    3. SE
    4. Project (1x1)
    5. Residual
    """
    def __init__(self, channels, expand_ratio=4, drop_path_prob=0.0):
        super(HybridBlock, self).__init__()
        hidden_dim = int(channels * expand_ratio)
        
        self.expand = nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.act1 = nn.SiLU(inplace=True)
        
        self.depthwise = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=7, padding=3, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.act2 = nn.SiLU(inplace=True)
        
        self.se = SqueezeExcite(hidden_dim, reduction=4)
        
        self.project = nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        identity = x
        
        out = self.expand(x)
        out = self.bn1(out)
        out = self.act1(out)
        
        out = self.depthwise(out)
        out = self.bn2(out)
        out = self.act2(out)
        
        out = self.se(out)
        
        out = self.project(out)
        out = self.bn3(out)
        
        out = self.drop_path(out)
        out = out + identity
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        if len(in_shape) == 3:
            in_channels = in_shape[0]
        elif len(in_shape) == 4:
            in_channels = in_shape[1]
        else:
            in_channels = 3
            
        # Reduced channel progression: 40 -> 80 -> 160 -> 320
        # This keeps the architecture deep enough for accuracy while staying under 5M params.
        
        # Stem: 3 -> 40
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 channels, 32x32 -> 16x16
        # 2 ConvNeXt blocks
        self.stage1 = nn.Sequential(
            ConvNeXtBlock(40, drop_path_prob=0.0),
            ConvNeXtBlock(40, drop_path_prob=0.0),
            nn.Conv2d(40, 80, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 80 channels, 16x16 -> 8x8
        # 2 Hybrid blocks
        self.stage2 = nn.Sequential(
            HybridBlock(80, expand_ratio=4, drop_path_prob=0.0),
            HybridBlock(80, expand_ratio=4, drop_path_prob=0.0),
            nn.Conv2d(80, 160, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 160 channels, 8x8 -> 4x4
        # 2 ConvNeXt blocks
        self.stage3 = nn.Sequential(
            ConvNeXtBlock(160, drop_path_prob=0.0),
            ConvNeXtBlock(160, drop_path_prob=0.0),
            nn.Conv2d(160, 320, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 320 channels, 4x4
        # 2 Hybrid blocks
        self.stage4 = nn.Sequential(
            HybridBlock(320, expand_ratio=4, drop_path_prob=0.0),
            HybridBlock(320, expand_ratio=4, drop_path_prob=0.0)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
        self.to(device)

    def forward(self, x):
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
        
        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=prm['lr'],
            betas=(prm['momentum'], 0.999),
            weight_decay=1e-4
        )
        
        self.batch_size = prm.get('batch', 128)
        
        return self.optimizer

    def learn(self, train_data):
        self.train()
        
        try:
            total_steps = len(train_data)
        except (TypeError, AttributeError):
            total_steps = 1000
        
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
            
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            
            self.optimizer.step()
            scheduler.step()