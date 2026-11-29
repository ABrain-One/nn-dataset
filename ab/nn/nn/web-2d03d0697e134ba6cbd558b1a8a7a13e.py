import torch
import torch.nn as nn
import torch.nn.functional as F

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
        keep_prob = 1. - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class GatedSepBlock(nn.Module):
    """
    Depthwise Separable Convolution with Sigmoid Gating.
    Structure:
    Input -> DWConv -> BN -> SiLU -> PWConv -> BN -> SiLU -> * Gate -> + Identity
    Gate: Input -> 1x1 Conv -> Sigmoid
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super(GatedSepBlock, self).__init__()
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        # Gating mechanism
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        identity = x
        
        out = self.dw_conv(x)
        out = self.bn1(out)
        out = self.act(out)
        
        out = self.pw_conv(out)
        out = self.bn2(out)
        out = self.act(out)
        
        gate = self.gate_conv(x)
        gate = torch.sigmoid(gate)
        
        out = out * gate
        out = self.drop_path(out)
        
        return identity + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input: (B, C, H, W)
        # We assume standard CIFAR 32x32x3, but derive spatial dims if possible to be safe.
        # However, the rules say "Do not hard-code the input resolution; derive what you need from in_shape."
        # in_shape is typically (C, H, W) or (H, W, C). Let's assume (C, H, W) is standard for PyTorch inputs in this context, 
        # or we can just rely on AdaptiveAvgPool2d at the end to handle any spatial size.
        
        # Architecture:
        # Stem: 3 -> 48 (32x32)
        # Stage 1: 48 -> 96 (16x16)
        # Stage 2: 96 -> 192 (8x8)
        # Stage 3: 192 -> 384 (4x4)
        # Head: GAP -> FC
        
        # Channel progression: 48, 96, 192, 384 (Avoids 64-128-256-512)
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, downsample to 16x16, expand to 96
        self.stage1 = nn.Sequential(
            GatedSepBlock(48, drop_path_prob=0.05),
            GatedSepBlock(48, drop_path_prob=0.10),
            nn.Sequential(
                nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(96),
                nn.SiLU(inplace=True)
            ),
            GatedSepBlock(96, drop_path_prob=0.15),
            GatedSepBlock(96, drop_path_prob=0.20),
        )
        
        # Stage 2: 96 channels, downsample to 8x8, expand to 192
        self.stage2 = nn.Sequential(
            GatedSepBlock(96, drop_path_prob=0.25),
            GatedSepBlock(96, drop_path_prob=0.30),
            nn.Sequential(
                nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(192),
                nn.SiLU(inplace=True)
            ),
            GatedSepBlock(192, drop_path_prob=0.35),
            GatedSepBlock(192, drop_path_prob=0.40),
        )
        
        # Stage 3: 192 channels, downsample to 4x4, expand to 384
        self.stage3 = nn.Sequential(
            GatedSepBlock(192, drop_path_prob=0.45),
            GatedSepBlock(192, drop_path_prob=0.50),
            nn.Sequential(
                nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(384),
                nn.SiLU(inplace=True)
            ),
            GatedSepBlock(384, drop_path_prob=0.55),
            GatedSepBlock(384, drop_path_prob=0.60),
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