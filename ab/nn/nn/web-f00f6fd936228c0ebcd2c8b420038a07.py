import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GatedSEBlock(nn.Module):
    """
    Gated Squeeze-and-Excitation block.
    Uses a gating mechanism (SiLU) before the final sigmoid to allow the network to 'turn off' specific channels more aggressively.
    """
    def __init__(self, channels, reduction=4):
        super(GatedSEBlock, self).__init__()
        mid_channels = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, mid_channels)
        self.fc2 = nn.Linear(mid_channels, channels)
        self.act = nn.SiLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        y = x.mean(dim=(2, 3))  # Global Average Pooling
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y.view(b, c, 1, 1)

class GhostModule(nn.Module):
    """
    Ghost Module: generates cheap ghost features via linear operations (depthwise conv).
    This allows for wider channels without proportional parameter increase, aiding capacity in one epoch.
    """
    def __init__(self, in_channels, out_channels, ratio=2, dw_kernel=3):
        super(GhostModule, self).__init__()
        self.ghost_bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // ratio, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // ratio),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels // ratio, out_channels, kernel_size=dw_kernel, padding=dw_kernel // 2, groups=out_channels // ratio, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.ghost_bottleneck(x)

class HybridBlock(nn.Module):
    """
    A hybrid block combining a standard depthwise-separable convolution path with a Ghost path.
    The output is a concatenation of the two paths, projected back to the original channel count via a 1x1 conv.
    This creates a 'wide' intermediate representation that is then compressed.
    """
    def __init__(self, channels, use_se=True):
        super(HybridBlock, self).__init__()
        # Path 1: Standard Depthwise Separable
        self.path1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        # Path 2: Ghost Module (expands to 2*channels then compresses? No, let's keep it simple: Ghost expands to channels)
        # To make it distinct, let's have the Ghost path produce 2*channels and then we concatenate?
        # Actually, simpler: Path 1 produces channels. Path 2 (Ghost) produces channels.
        # We concatenate them to 2*channels, then project back to channels.
        self.path2 = GhostModule(channels, channels, ratio=2)
        
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        self.se = GatedSEBlock(channels) if use_se else nn.Identity()
        
    def forward(self, x):
        out1 = self.path1(x)
        out2 = self.path2(x)
        concat = torch.cat([out1, out2], dim=1)
        out = self.fuse(concat)
        out = self.se(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Unique channel progression: 48, 96, 192, 384
        # This avoids the standard 64-128-256-512 and 32-64-128-256 patterns.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, 32x32
        # 2 Hybrid Blocks
        self.stage1 = nn.Sequential(
            HybridBlock(48, use_se=False),
            HybridBlock(48, use_se=False),
        )
        
        # Transition 1: 48 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, 16x16
        # 3 Hybrid Blocks
        self.stage2 = nn.Sequential(
            HybridBlock(96, use_se=False),
            HybridBlock(96, use_se=False),
            HybridBlock(96, use_se=False),
        )
        
        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels, 8x8
        # 3 Hybrid Blocks with SE
        self.stage3 = nn.Sequential(
            HybridBlock(192, use_se=True),
            HybridBlock(192, use_se=True),
            HybridBlock(192, use_se=True),
        )
        
        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384 channels, 4x4
        # 2 Hybrid Blocks with SE
        self.stage4 = nn.Sequential(
            HybridBlock(384, use_se=True),
            HybridBlock(384, use_se=True),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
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