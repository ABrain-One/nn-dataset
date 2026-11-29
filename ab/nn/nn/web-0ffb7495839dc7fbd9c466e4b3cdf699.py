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

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class GatedSEBlock(nn.Module):
    """
    Combines the gating mechanism from the model to improve with SE attention.
    The gate controls the magnitude of the SE-modulated feature map.
    """
    def __init__(self, channels, reduction=16):
        super(GatedSEBlock, self).__init__()
        self.se = SEBlock(channels, reduction)
        # The gate is a 1x1 conv that produces a sigmoid output
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_act = nn.Sigmoid()

    def forward(self, x):
        # Apply SE attention
        x_se = self.se(x)
        # Apply gating
        gate = self.gate_conv(x)
        gate = self.gate_act(gate)
        # Combine
        return x_se * gate

class DualPathBlock(nn.Module):
    """
    A block inspired by the Fractal structure but simplified and enhanced with SE and Gating.
    It splits the input into two branches:
    1. A depthwise-separable path with SE attention.
    2. A 1x1 convolution path.
    These are combined, then passed through a GatedSE block.
    A residual connection is added.
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super(DualPathBlock, self).__init__()
        
        # Branch 1: Depthwise Separable
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.SiLU(inplace=True)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
        # Branch 2: 1x1 Conv
        self.conv_1x1 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        
        # Combine branches
        self.combine_act = nn.SiLU(inplace=True)
        
        # Gated SE Block
        self.gated_se = GatedSEBlock(channels, reduction=8)
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        identity = x
        
        # Branch 1
        out1 = self.dw_conv(x)
        out1 = self.bn1(out1)
        out1 = self.act1(out1)
        out1 = self.pw_conv(out1)
        out1 = self.bn2(out1)
        
        # Branch 2
        out2 = self.conv_1x1(x)
        out2 = self.bn3(out2)
        
        # Combine
        out = out1 + out2
        out = self.combine_act(out)
        
        # Apply Gated SE
        out = self.gated_se(out)
        
        # Residual
        out = identity + out
        out = self.drop_path(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 48 -> 96 -> 192 -> 384
        # This avoids the standard 64-128-256-512.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels
        self.stage1 = nn.Sequential(
            DualPathBlock(48),
            DualPathBlock(48),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels
        self.stage2 = nn.Sequential(
            DualPathBlock(96),
            DualPathBlock(96),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels
        self.stage3 = nn.Sequential(
            DualPathBlock(192),
            DualPathBlock(192),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384 channels (No downsample)
        self.stage4 = nn.Sequential(
            DualPathBlock(384),
            DualPathBlock(384)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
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