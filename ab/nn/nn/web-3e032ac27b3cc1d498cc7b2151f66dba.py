import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth"""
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

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class CompactBlock(nn.Module):
    """
    Compact residual block using Depthwise Separable Convolutions.
    Structure: DW Conv 3x3 -> BN -> Act -> PW Conv 1x1 -> BN -> SE -> Act
    This is significantly cheaper than standard ResNet blocks (which use two 3x3 convs).
    """
    def __init__(self, in_channels, out_channels, stride=1, drop_path_prob=0.0):
        super(CompactBlock, self).__init__()
        self.needs_proj = (in_channels != out_channels) or (stride != 1)
        
        # Main Path
        # Depthwise Convolution: 3x3, groups=in_channels
        # Note: If in_channels != out_channels, standard DW conv keeps channels.
        # To change channels, we usually do a 1x1 conv first or last.
        # Let's use a standard efficient pattern:
        # If in != out, we project in the shortcut.
        # The main path DW conv operates on in_channels? 
        # Actually, if we want out_channels, and we use DW conv, the output channels of DW conv is in_channels.
        # So we need a PW conv to change to out_channels.
        
        # Pattern:
        # 1. DW Conv (in -> in, 3x3, stride)
        # 2. BN, Act
        # 3. PW Conv (in -> out, 1x1)
        # 4. BN, SE, Act
        
        self.dw_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.act1 = nn.SiLU(inplace=True)
        
        self.pw_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)
        self.act2 = nn.SiLU(inplace=True)
        
        # Shortcut
        if self.needs_proj:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
            
        self.drop_path = DropPath(drop_path_prob) if drop_path_prob > 0.0 else nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.dw_conv(x)
        out = self.bn1(out)
        out = self.act1(out)
        
        out = self.pw_conv(out)
        out = self.bn2(out)
        out = self.se(out)
        out = self.act2(out)
        
        out = self.drop_path(out)
        out += identity
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # Architecture Design for < 5M params
        # Stem: in -> 24
        # Stage 1: 24 -> 48 (2 blocks)
        # Stage 2: 48 -> 96 (3 blocks)
        # Stage 3: 96 -> 192 (4 blocks)
        # Head: GAP -> FC
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 24 -> 48
        # Block 1: 24->48, stride 2.
        #   DW: 24*9=216. PW: 24*48=1152. Shortcut: 24*48=1152. Total ~2.5k
        # Block 2: 48->48, stride 1.
        #   DW: 48*9=432. PW: 48*48=2304. Shortcut: 0. Total ~2.7k
        self.stage1 = nn.Sequential(
            CompactBlock(24, 48, stride=2, drop_path_prob=0.0),
            CompactBlock(48, 48, stride=1, drop_path_prob=0.0)
        )
        
        # Stage 2: 48 -> 96
        # Block 1: 48->96, stride 2.
        #   DW: 48*9=432. PW: 48*96=4608. Shortcut: 48*96=4608. Total ~9.6k
        # Block 2: 96->96, stride 1.
        #   DW: 96*9=864. PW: 96*96=9216. Total ~10k
        # Block 3: 96->96, stride 1.
        #   Total ~10k
        self.stage2 = nn.Sequential(
            CompactBlock(48, 96, stride=2, drop_path_prob=0.05),
            CompactBlock(96, 96, stride=1, drop_path_prob=0.05),
            CompactBlock(96, 96, stride=1, drop_path_prob=0.05)
        )
        
        # Stage 3: 96 -> 192
        # Block 1: 96->192, stride 2.
        #   DW: 96*9=864. PW: 96*192=18432. Shortcut: 96*192=18432. Total ~37.7k
        # Block 2: 192->192, stride 1.
        #   DW: 192*9=1728. PW: 192*192=36864. Total ~38.6k
        # Block 3: 192->192, stride 1.
        #   Total ~38.6k
        # Block 4: 192->192, stride 1.
        #   Total ~38.6k
        self.stage3 = nn.Sequential(
            CompactBlock(96, 192, stride=2, drop_path_prob=0.10),
            CompactBlock(192, 192, stride=1, drop_path_prob=0.10),
            CompactBlock(192, 192, stride=1, drop_path_prob=0.10),
            CompactBlock(192, 192, stride=1, drop_path_prob=0.10)
        )
        
        # Head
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