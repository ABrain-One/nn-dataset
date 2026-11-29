import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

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
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class InvertedBottleneckLeaf(nn.Module):
    """
    ConvNeXt-style inverted bottleneck leaf (P2, step 3.4):
    DW 7x7 -> BN -> GELU -> expand 1x1 -> GELU -> project 1x1 -> BN
    The 7x7 kernel (step 3.5) enlarges receptive field at low cost.
    Expansion ratio 2 keeps param count manageable.
    """
    def __init__(self, channels: int, expand_ratio: int = 2):
        super().__init__()
        channels = int(channels)
        hidden = channels * expand_ratio
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.GELU()
        self.expand = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.act2 = nn.GELU()
        self.project = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        x = self.dw_conv(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.expand(x)
        x = self.act2(x)
        x = self.project(x)
        x = self.bn2(x)
        return x

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block with Inverted Bottleneck leaf.
    Base case: InvertedBottleneckLeaf (7x7 DW + expand + GELU + project).
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, expand_ratio: int = 2):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        self.leaf = InvertedBottleneckLeaf(channels, expand_ratio=expand_ratio)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            return self.leaf(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes SE (Squeeze-and-Excitation) block for channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8, expand_ratio=2):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, expand_ratio=expand_ratio)
        self.drop_path = DropPath(0.0)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.branch(x)
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = out * y
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Widths: 64 -> 128 -> 256 -> 384 (reduced final stage to save params
        # since the inverted bottleneck with 7x7 DW adds significant params)
        # Expand ratio 2 in the leaf (instead of ConvNeXt's 4) to fit under 5M.
        
        stem_width = 64
        w1 = 64
        w2 = 128
        w3 = 256
        w4 = 384
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32, depth 2 (reduced from 3 to save params)
        self.stage1 = nn.Sequential(
            FractalResBlock(w1, depth=2, expand_ratio=2),
            FractalResBlock(w1, depth=2, expand_ratio=2),
        )
        
        self.trans1 = nn.Sequential(
            nn.Conv2d(w1, w2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(w2),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(w2, depth=2, expand_ratio=2),
            FractalResBlock(w2, depth=2, expand_ratio=2),
        )
        
        self.trans2 = nn.Sequential(
            nn.Conv2d(w2, w3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(w3),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(w3, depth=2, expand_ratio=2),
            FractalResBlock(w3, depth=2, expand_ratio=2),
        )
        
        self.trans3 = nn.Sequential(
            nn.Conv2d(w3, w4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(w4),
            nn.GELU()
        )
        
        # Stage 4: 384 channels, 4x4, 1 block
        self.stage4 = nn.Sequential(
            FractalResBlock(w4, depth=1, expand_ratio=2),
        )
        
        # Global Context Aggregator
        self.gca = nn.Sequential(
            nn.Linear(w4, 128),
            nn.GELU(),
            nn.Linear(128, w4),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Linear(w4, n_classes)
        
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
        
        b, c, h, w = x.size()
        x_pooled = x.mean(dim=[2, 3])
        context = self.gca(x_pooled)
        context = context.view(b, c, 1, 1)
        x = x * context
        x = x.mean(dim=[2, 3])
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