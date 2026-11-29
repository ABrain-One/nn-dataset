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
    """Squeeze-and-Excite module."""
    def __init__(self, in_ch, reduction_ratio=4):
        super(SqueezeExcite, self).__init__()
        se_ch = max(4, int(in_ch // reduction_ratio))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_ch, se_ch, bias=False)
        self.fc2 = nn.Linear(se_ch, in_ch, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y.view(b, c, 1, 1)

class FractalGatedBlock(nn.Module):
    """
    A block that combines Fractal (recursive) structure with Gating.
    Structure:
    1. Input is split into two parallel paths.
    2. Left path: Recursive FractalGatedBlock (depth-1).
    3. Right path: Recursive FractalGatedBlock (depth-1) applied twice in series.
    4. Outputs are combined via FractalDropPath (stochastic mean).
    5. The result is processed by a depthwise-separable conv + BN + SiLU.
    6. A Squeeze-Excite gate is applied to the processed output.
    7. The gated output is added to the original input (residual).
    """
    def __init__(self, channels, depth=2, drop_prob=0.0):
        super(FractalGatedBlock, self).__init__()
        self.channels = channels
        self.depth = depth
        
        # Base processing unit (applied at the leaves of the fractal tree)
        # Depthwise separable conv + BN + SiLU
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        # Squeeze-Excite
        self.se = SqueezeExcite(channels, reduction_ratio=4)
        
        # DropPath
        self.drop_path = nn.Identity()
        if drop_prob > 0.0:
            self.drop_path = DropPath(drop_prob)
            
        # Recursive structure
        if depth > 1:
            self.left = FractalGatedBlock(channels, depth - 1, drop_prob)
            self.right_1 = FractalGatedBlock(channels, depth - 1, drop_prob)
            self.right_2 = FractalGatedBlock(channels, depth - 1, drop_prob)
            self.join = FractalDropPath(drop_prob)
        else:
            self.left = None
            self.right_1 = None
            self.right_2 = None
            self.join = None

    def forward(self, x):
        if self.depth == 1:
            # Base case: Just the processing unit
            out = self.dw_conv(x)
            out = self.pw_conv(out)
            out = self.bn(out)
            out = self.act(out)
            out = self.se(out)
            out = self.drop_path(out)
            return out
        
        # Recursive case
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        combined = self.join([out_left, out_right])
        
        # Process the combined output
        out = self.dw_conv(combined)
        out = self.pw_conv(out)
        out = self.bn(out)
        out = self.act(out)
        out = self.se(out)
        out = self.drop_path(out)
        
        # Residual connection
        return x + out

class FractalDropPath(nn.Module):
    """
    Combines multiple inputs by randomly dropping some and averaging the rest.
    """
    def __init__(self, drop_prob: float = 0.0):
        super(FractalDropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: list) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 48 -> 96 -> 192 -> 384
        # This is distinct from 64-128-256-512.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        # Two FractalGatedBlocks at 48, then downsample to 96, then two at 96.
        self.stage1 = nn.Sequential(
            FractalGatedBlock(48, depth=2, drop_prob=0.0),
            FractalGatedBlock(48, depth=2, drop_prob=0.0),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            FractalGatedBlock(96, depth=2, drop_prob=0.0),
            FractalGatedBlock(96, depth=2, drop_prob=0.0),
        )
        
        # Stage 2: 96 -> 192
        self.stage2 = nn.Sequential(
            FractalGatedBlock(96, depth=2, drop_prob=0.0),
            FractalGatedBlock(96, depth=2, drop_prob=0.0),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            FractalGatedBlock(192, depth=2, drop_prob=0.0),
            FractalGatedBlock(192, depth=2, drop_prob=0.0),
        )
        
        # Stage 3: 192 -> 384
        self.stage3 = nn.Sequential(
            FractalGatedBlock(192, depth=2, drop_prob=0.0),
            FractalGatedBlock(192, depth=2, drop_prob=0.0),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
            FractalGatedBlock(384, depth=2, drop_prob=0.0),
            FractalGatedBlock(384, depth=2, drop_prob=0.0),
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