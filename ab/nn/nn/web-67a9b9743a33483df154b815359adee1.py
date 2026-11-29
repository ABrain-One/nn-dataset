import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """
    Stochastic Depth / Drop Path implementation.
    """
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

class DualPathBlock(nn.Module):
    """
    A block that processes input through two parallel paths:
    1. Depthwise-separable path (local feature extraction)
    2. Pointwise path (global channel mixing)
    Combines them with a learned gating mechanism.
    """
    def __init__(self, channels, se_reduction=8):
        super(DualPathBlock, self).__init__()
        self.channels = channels
        
        # Path 1: Depthwise Separable
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.SiLU(inplace=True)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
        # Path 2: Pointwise (Global mixing)
        self.pw_path = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        # SE Block for channel attention
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.SiLU(inplace=True),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )
        
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        identity = x
        
        # Path 1: DW -> BN -> Act -> PW -> BN
        out1 = self.dw_conv(x)
        out1 = self.bn1(out1)
        out1 = self.act1(out1)
        out1 = self.pw_conv(out1)
        out1 = self.bn2(out1)
        
        # Path 2: PW -> BN -> Act
        out2 = self.pw_path(x)
        
        # Combine paths
        combined = out1 + out2
        
        # Apply SE
        b, c, h, w = combined.size()
        se_out = self.se(combined)
        combined = combined * se_out.view(b, c, 1, 1)
        
        # Gating
        gate = self.gate(x)
        out = identity + (combined * gate)
        
        return self.drop_path(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 40 (Light stem)
        # Stage 1: 40 channels, 32x32 (3 DualPathBlocks)
        # Transition: 40 -> 80, 32x32 -> 16x16
        # Stage 2: 80 channels, 16x16 (3 DualPathBlocks)
        # Transition: 80 -> 160, 16x16 -> 8x8
        # Stage 3: 160 channels, 8x8 (3 DualPathBlocks)
        # Transition: 160 -> 320, 8x8 -> 4x4
        # Stage 4: 320 channels, 4x4 (2 DualPathBlocks)
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 channels
        self.stage1 = nn.Sequential(
            DualPathBlock(40),
            DualPathBlock(40),
            DualPathBlock(40),
        )
        
        # Transition 1: 40 -> 80, downsample
        self.trans1 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 80 channels
        self.stage2 = nn.Sequential(
            DualPathBlock(80),
            DualPathBlock(80),
            DualPathBlock(80),
        )
        
        # Transition 2: 80 -> 160, downsample
        self.trans2 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 160 channels
        self.stage3 = nn.Sequential(
            DualPathBlock(160),
            DualPathBlock(160),
            DualPathBlock(160),
        )
        
        # Transition 3: 160 -> 320, downsample
        self.trans3 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 320 channels
        self.stage4 = nn.Sequential(
            DualPathBlock(320),
            DualPathBlock(320),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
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