import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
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

class MBConvBlock(nn.Module):
    """
    MobileNetV2-style Inverted Residual Block with SE attention.
    """
    def __init__(self, in_ch, out_ch, stride=1, expansion=4, drop_prob=0.0):
        super(MBConvBlock, self).__init__()
        self.use_residual = (in_ch == out_ch) and (stride == 1)
        
        mid_ch = in_ch * expansion
        # 1x1 expand
        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True)
        )
        # 3x3 depthwise
        self.depthwise = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, 3, stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True)
        )
        # 1x1 project
        self.project = nn.Sequential(
            nn.Conv2d(mid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        # SE Block
        # Fixed: AdaptiveAvgPool2d(1) flattens spatial dims, so Linear acts on global features.
        # The output shape is (N, out_ch, 1, 1).
        # We need to reshape to (N, out_ch) for Linear, then back to (N, out_ch, 1, 1) for broadcasting.
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),  # (N, C, 1, 1) -> (N, C)
            nn.Linear(out_ch, max(1, out_ch // 16)),
            nn.SiLU(inplace=True),
            nn.Linear(max(1, out_ch // 16), out_ch),
            nn.Sigmoid(),
            nn.Unflatten(1, (out_ch, 1, 1)) # (N, C) -> (N, C, 1, 1)
        )
        
        self.drop_path = DropPath(drop_prob)

    def forward(self, x):
        shortcut = x
        out = self.expand(x)
        out = self.depthwise(out)
        out = self.project(out)
        # Apply SE
        se = self.se(out)
        out = out * se
        if self.use_residual:
            out = self.drop_path(out) + shortcut
        return out

class FractalBlock(nn.Module):
    """
    Fractal Block from Model 1: Recursive depthwise separable convs with stochastic averaging.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)  

        activation_layer = nn.SiLU(inplace=True)
        conv_layer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )
        norm_layer = nn.BatchNorm2d(channels)

        # Assemble Convolutional Sequence
        self.conv = nn.Sequential(
            conv_layer,
            norm_layer,
            activation_layer
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active =[inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        in_ch = in_shape[1]
        
        # Reduced channel progression to fit under 5M parameters: 32, 64, 128, 256
        # Structure:
        # Stem: 3 -> 32
        # Stage 1: 32 -> 64 (2x down)
        # Stage 2: 64 -> 128 (2x down)
        # Stage 3: 128 -> 256 (2x down)
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64
        # Uses FractalBlock for depth efficiency and MBConv for expressiveness
        self.stage1 = nn.Sequential(
            FractalBlock(2, 32, 0.0), # 2 columns fractal
            MBConvBlock(32, 32, stride=1, expansion=4),
            MBConvBlock(32, 64, stride=2, expansion=4),
            FractalBlock(2, 64, 0.0),
            MBConvBlock(64, 64, stride=1, expansion=4),
        )
        
        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            FractalBlock(2, 64, 0.0),
            MBConvBlock(64, 64, stride=1, expansion=4),
            MBConvBlock(64, 128, stride=2, expansion=4),
            FractalBlock(2, 128, 0.0),
            MBConvBlock(128, 128, stride=1, expansion=4),
            MBConvBlock(128, 128, stride=1, expansion=4),
        )
        
        # Stage 3: 128 -> 256
        self.stage3 = nn.Sequential(
            FractalBlock(2, 128, 0.0),
            MBConvBlock(128, 128, stride=1, expansion=4),
            MBConvBlock(128, 256, stride=2, expansion=4),
            FractalBlock(2, 256, 0.0),
            MBConvBlock(256, 256, stride=1, expansion=4),
            MBConvBlock(256, 256, stride=1, expansion=4),
            MBConvBlock(256, 256, stride=1, expansion=4),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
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