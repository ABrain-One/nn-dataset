import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth."""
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

class SqueezeExcite(nn.Module):
    def __init__(self, in_ch, out_ch, ratio=4):
        super(SqueezeExcite, self).__init__()
        hidden = max(8, in_ch // ratio)
        self.fc1 = nn.Linear(in_ch, hidden)
        self.fc2 = nn.Linear(hidden, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1)
        y = y.view(b, c)
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return y.view(b, c, 1, 1)

class FractalGateBlock(nn.Module):
    """
    Combines the recursive branching idea from Model 1 (FractalBlock) with 
    the efficiency of depthwise separable convs and gating from Design 1/Model to improve.
    Structure: 
    Input -> [Branch A (Identity)] and [Branch B (Deep Path)]
    Branch B: Expand (1x1) -> DW (3x3) -> SE -> Project (1x1)
    Combine: Sigmoid Gate on Branch B, add to Branch A.
    """
    def __init__(self, channels, drop_path_prob=0.0, se_ratio=4):
        super(FractalGateBlock, self).__init__()
        self.channels = channels
        
        # Branch B: Processing Path
        # 1. Expand
        self.expand = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        # 2. Depthwise
        self.dw = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        # 3. Squeeze-Excite
        self.se = SqueezeExcite(channels, channels, ratio=se_ratio)
        
        # 4. Project
        self.project = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        # Gating Mechanism
        # A lightweight 1x1 conv to generate the gate for the processed branch
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        self.drop_path = nn.Identity()
        if drop_path_prob > 0.0:
            self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        # Identity branch
        identity = x
        
        # Processed branch
        out = self.expand(x)
        out = self.dw(out)
        out = out * self.se(out)
        out = self.project(out)
        
        # Gate the processed branch
        gate = self.gate(x)
        out = out * gate
        
        # Combine
        out = identity + out
        out = self.drop_path(out)
        
        return out

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, use_bn=True):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 48
        # Stage 1: 48 -> 96 (2x downsample)
        # Stage 2: 96 -> 192 (2x downsample)
        # Stage 3: 192 -> 384 (2x downsample)
        # Head: GAP -> FC
        
        # We use a unique channel progression: 48, 96, 192, 384
        # This avoids the standard 64-128-256-512.
        
        self.stem = ConvBlock(3, 48, kernel_size=3, stride=1, padding=1)
        
        # Stage 1: 48 -> 96
        # 2 FractalGateBlocks at 48, then downsample to 96, then 2 FractalGateBlocks at 96
        self.stage1 = nn.Sequential(
            FractalGateBlock(48, drop_path_prob=0.0),
            FractalGateBlock(48, drop_path_prob=0.0),
            ConvBlock(48, 96, kernel_size=3, stride=2, padding=1),
            FractalGateBlock(96, drop_path_prob=0.0),
            FractalGateBlock(96, drop_path_prob=0.0),
        )
        
        # Stage 2: 96 -> 192
        self.stage2 = nn.Sequential(
            FractalGateBlock(96, drop_path_prob=0.0),
            FractalGateBlock(96, drop_path_prob=0.0),
            ConvBlock(96, 192, kernel_size=3, stride=2, padding=1),
            FractalGateBlock(192, drop_path_prob=0.0),
            FractalGateBlock(192, drop_path_prob=0.0),
        )
        
        # Stage 3: 192 -> 384
        self.stage3 = nn.Sequential(
            FractalGateBlock(192, drop_path_prob=0.0),
            FractalGateBlock(192, drop_path_prob=0.0),
            ConvBlock(192, 384, kernel_size=3, stride=2, padding=1),
            FractalGateBlock(384, drop_path_prob=0.0),
            FractalGateBlock(384, drop_path_prob=0.0),
        )
        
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