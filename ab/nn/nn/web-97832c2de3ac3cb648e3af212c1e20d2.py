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

class ParallelResidualBlock(nn.Module):
    """
    A block that processes the input through two parallel paths:
    1. A depthwise-separable path (3x3 DW -> 1x1 PW)
    2. A 1x1 pointwise path
    The outputs are summed, normalized, and activated.
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super(ParallelResidualBlock, self).__init__()
        
        # Path 1: Depthwise Separable
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)
        
        # Path 2: Pointwise
        self.pw_conv2 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw2 = nn.BatchNorm2d(channels)
        
        self.act = nn.SiLU(inplace=True)
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        # Path 1
        out1 = self.dw_conv(x)
        out1 = self.bn_dw(out1)
        out1 = self.act(out1)
        out1 = self.pw_conv(out1)
        out1 = self.bn_pw(out1)
        
        # Path 2
        out2 = self.pw_conv2(x)
        out2 = self.bn_pw2(out2)
        
        # Combine
        out = out1 + out2
        out = self.act(out)
        out = self.drop_path(out)
        
        # Residual
        out = out + x
        return out

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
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
        # Stem: 3 -> 32
        # Stage 1: 32 -> 64 (2x downsample)
        # Stage 2: 64 -> 128 (2x downsample)
        # Stage 3: 128 -> 256 (2x downsample)
        # Head: GAP -> FC
        
        # Channel progression: 32, 64, 128, 256
        # This is distinct from 64-128-256-512 and 48-96-192-384.
        
        self.stem = ConvBlock(3, 32, kernel_size=3, stride=1, padding=1)
        
        # Stage 1: 32 -> 64
        self.stage1 = nn.Sequential(
            ParallelResidualBlock(32),
            ParallelResidualBlock(32),
            ConvBlock(32, 64, kernel_size=3, stride=2, padding=1),
            ParallelResidualBlock(64),
        )
        
        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            ParallelResidualBlock(64),
            ParallelResidualBlock(64),
            ConvBlock(64, 128, kernel_size=3, stride=2, padding=1),
            ParallelResidualBlock(128),
            ParallelResidualBlock(128),
        )
        
        # Stage 3: 128 -> 256
        self.stage3 = nn.Sequential(
            ParallelResidualBlock(128),
            ParallelResidualBlock(128),
            ConvBlock(128, 256, kernel_size=3, stride=2, padding=1),
            ParallelResidualBlock(256),
            ParallelResidualBlock(256),
        )
        
        # Final refinement at high channel count
        self.head = nn.Sequential(
            ParallelResidualBlock(256),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        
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