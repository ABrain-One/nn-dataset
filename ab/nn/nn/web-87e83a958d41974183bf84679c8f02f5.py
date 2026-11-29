import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth / Drop Path"""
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

class FractalBlock(nn.Module):
    """
    Recursive fractal block from Model 1.
    n_columns=1: Depthwise Conv + Pointwise Conv + BN + SiLU
    n_columns>1: Recursive split with FractalDropPath
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalDropPath(nn.Module):
    """
    Aggregation of multiple inputs with stochastic depth.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs):
        if not self.training:
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class MBConvBlock(nn.Module):
    """
    MobileNetV3-style Inverted Residual Block.
    Structure: Expand (1x1) -> Depthwise (3x3) -> Project (1x1)
    """
    def __init__(self, in_ch, out_ch, expand_ratio=4, stride=1, drop_path_prob=0.0):
        super(MBConvBlock, self).__init__()
        self.use_shortcut = (stride == 1 and in_ch == out_ch)

        mid_ch = int(in_ch * expand_ratio)
        
        # Expansion
        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True)
        )
        
        # Depthwise
        self.dw = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True)
        )
        
        # Projection
        self.project = nn.Sequential(
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        shortcut = x
        out = self.expand(x)
        out = self.dw(out)
        out = self.project(out)
        out = self.drop_path(out)
        if self.use_shortcut:
            out = out + shortcut
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input size derivation
        # in_shape is (C, H, W)
        H, W = in_shape[1], in_shape[2]
        
        # Architecture Design:
        # Stem: 3 -> 48
        # Stage 1: 48 -> 96 (2x downsample)
        #   - 1x MBConv (48, 48, stride 1)
        #   - 1x MBConv (48, 96, stride 2)
        #   - 1x FractalBlock (n_columns=2, 96)
        # Stage 2: 96 -> 192 (2x downsample)
        #   - 1x MBConv (96, 96, stride 1)
        #   - 1x MBConv (96, 192, stride 2)
        #   - 1x FractalBlock (n_columns=2, 192)
        # Stage 3: 192 -> 384 (2x downsample)
        #   - 1x MBConv (192, 192, stride 1)
        #   - 1x MBConv (192, 384, stride 2)
        #   - 1x FractalBlock (n_columns=2, 384)
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        self.stage1 = nn.Sequential(
            MBConvBlock(48, 48, expand_ratio=4, stride=1, drop_path_prob=0.0),
            MBConvBlock(48, 96, expand_ratio=4, stride=2, drop_path_prob=0.0),
            FractalBlock(2, 96, 0.0)
        )
        
        # Stage 2: 96 -> 192
        self.stage2 = nn.Sequential(
            MBConvBlock(96, 96, expand_ratio=4, stride=1, drop_path_prob=0.0),
            MBConvBlock(96, 192, expand_ratio=4, stride=2, drop_path_prob=0.0),
            FractalBlock(2, 192, 0.0)
        )
        
        # Stage 3: 192 -> 384
        self.stage3 = nn.Sequential(
            MBConvBlock(192, 192, expand_ratio=4, stride=1, drop_path_prob=0.0),
            MBConvBlock(192, 384, expand_ratio=4, stride=2, drop_path_prob=0.0),
            FractalBlock(2, 384, 0.0)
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