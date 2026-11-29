import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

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

class ConvNormAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class HybridBlock(nn.Module):
    """
    A block that combines a depthwise-separable convolution path (from Model 1) 
    with a global context mixing path (inspired by the efficiency of Model 1's 
    fractal structure but simplified for depth).
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super().__init__()
        
        # Path 1: Local feature extraction (Depthwise + Pointwise)
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        self.act_dw = nn.SiLU(inplace=True)
        
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)
        
        # Path 2: Global context via 1x1 conv (cheap global mixing)
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_act = nn.Sigmoid()
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        # Local path
        out = self.dw_conv(x)
        out = self.bn_dw(out)
        out = self.act_dw(out)
        out = self.pw_conv(out)
        out = self.bn_pw(out)
        
        # Gate
        gate = self.gate_conv(x)
        gate = self.gate_act(gate)
        
        # Combine: Identity + (Out * Gate)
        out = x + (out * gate)
        
        return self.drop_path(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 48 -> 96 -> 192 -> 384
        # This is distinct from 64-128-256-512 and 32-64-128-256.
        
        # Stem: Large receptive field to capture context early (like Model 2's initial 5x5 or 7x7, but adapted)
        # We use a 3x3 conv followed by a 3x3 stride 2 to get down to 16x16 quickly.
        self.stem = nn.Sequential(
            ConvNormAct(3, 48, kernel_size=3, stride=1, padding=1),
            ConvNormAct(48, 48, kernel_size=3, stride=2, padding=1)
        )
        
        # Stage 1: 16x16, 48 channels
        # 4 blocks of HybridBlock
        self.stage1 = nn.Sequential(
            HybridBlock(48, drop_path_prob=0.0),
            HybridBlock(48, drop_path_prob=0.0),
            HybridBlock(48, drop_path_prob=0.0),
            HybridBlock(48, drop_path_prob=0.0),
        )
        
        # Transition to Stage 2: 8x8, 96 channels
        self.trans1 = ConvNormAct(48, 96, kernel_size=3, stride=2, padding=1)
        
        # Stage 2: 8x8, 96 channels
        # 4 blocks of HybridBlock
        self.stage2 = nn.Sequential(
            HybridBlock(96, drop_path_prob=0.0),
            HybridBlock(96, drop_path_prob=0.0),
            HybridBlock(96, drop_path_prob=0.0),
            HybridBlock(96, drop_path_prob=0.0),
        )
        
        # Transition to Stage 3: 4x4, 192 channels
        self.trans2 = ConvNormAct(96, 192, kernel_size=3, stride=2, padding=1)
        
        # Stage 3: 4x4, 192 channels
        # 4 blocks of HybridBlock
        self.stage3 = nn.Sequential(
            HybridBlock(192, drop_path_prob=0.0),
            HybridBlock(192, drop_path_prob=0.0),
            HybridBlock(192, drop_path_prob=0.0),
            HybridBlock(192, drop_path_prob=0.0),
        )
        
        # Transition to Head: 192 channels, keep spatial 4x4 for a small FC or GAP?
        # Model 1 uses GAP. Model 2 uses 6x6. 
        # Let's use a final 1x1 conv to project to 384 channels, then GAP.
        # This adds capacity in the final stage.
        self.head_conv = ConvNormAct(192, 384, kernel_size=1, stride=1, padding=0)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        # Initialize weights
        self._init_weights()
        self.to(device)

    def _init_weights(self):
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
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        x = self.head_conv(x)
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