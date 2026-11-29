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
    def __init__(self, in_channels, rd=16):
        super(SqueezeExcite, self).__init__()
        rd_channels = max(in_channels // rd, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, rd_channels, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(rd_channels, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ParallelFractalBlock(nn.Module):
    """
    A block that splits the input into two parallel branches of depthwise separable convolutions,
    applies Squeeze-Excite to one branch, and combines them via averaging (FractalDropPath logic).
    This mimics the 'Fractal' structure of Model 1 but with a simpler, more efficient 2-branch implementation
    that includes SE gating.
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super(ParallelFractalBlock, self).__init__()
        self.channels = channels
        
        # Branch 1: Standard Depthwise Separable
        self.branch1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        # Branch 2: Depthwise Separable + Squeeze Excite
        self.branch2_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.branch2_se = SqueezeExcite(channels, rd=16)
        
        self.act = nn.SiLU(inplace=True)
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        # Process branches
        out1 = self.branch1(x)
        out2 = self.branch2_conv(x)
        out2 = self.branch2_se(out2)
        
        # Combine via averaging (similar to FractalDropPath with prob 0)
        out = (out1 + out2) / 2.0
        out = self.act(out)
        
        # Residual connection
        out = x + self.drop_path(out)
        return out

class DownsampleBlock(nn.Module):
    """
    A block that downsamples and changes channels using a strided depthwise separable conv.
    Includes a 1x1 projection to match dimensions if needed.
    """
    def __init__(self, in_ch, out_ch, stride=2):
        super(DownsampleBlock, self).__init__()
        # Use stride 2 on depthwise conv to downsample spatially
        self.dw_conv = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act = nn.SiLU(inplace=True)
        
        # Project to out_ch
        self.pw_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        
    def forward(self, x):
        x = self.dw_conv(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.pw_conv(x)
        x = self.bn2(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 40
        # Stage 1: 40 -> 80 (Downsample)
        # Stage 2: 80 -> 160 (Downsample)
        # Stage 3: 160 -> 320 (Downsample)
        # Head: GAP -> FC
        
        # Channel progression: 40, 80, 160, 320
        # This is distinct from 64-128-256-512, 48-96-192-384, and 32-64-128-256.
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 -> 80
        self.stage1 = nn.Sequential(
            ParallelFractalBlock(40, drop_path_prob=0.0),
            ParallelFractalBlock(40, drop_path_prob=0.0),
            DownsampleBlock(40, 80, stride=2),
            ParallelFractalBlock(80, drop_path_prob=0.0),
            ParallelFractalBlock(80, drop_path_prob=0.0),
        )
        
        # Stage 2: 80 -> 160
        self.stage2 = nn.Sequential(
            ParallelFractalBlock(80, drop_path_prob=0.0),
            ParallelFractalBlock(80, drop_path_prob=0.0),
            DownsampleBlock(80, 160, stride=2),
            ParallelFractalBlock(160, drop_path_prob=0.0),
            ParallelFractalBlock(160, drop_path_prob=0.0),
        )
        
        # Stage 3: 160 -> 320
        self.stage3 = nn.Sequential(
            ParallelFractalBlock(160, drop_path_prob=0.0),
            ParallelFractalBlock(160, drop_path_prob=0.0),
            DownsampleBlock(160, 320, stride=2),
            ParallelFractalBlock(320, drop_path_prob=0.0),
            ParallelFractalBlock(320, drop_path_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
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