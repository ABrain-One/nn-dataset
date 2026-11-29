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

class LayerNorm2d(nn.Module):
    """
    Layer Normalization over spatial dimensions (H*W) for 4D feature maps.
    This is the correct way to apply LayerNorm to convolutional feature maps,
    as described in ConvNeXt (P5): 'layer normalization' applied to the
    spatial dimensions of the feature map.
    """
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        # x: (B, C, H, W)
        mean = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias

class ConvNeXtLeaf(nn.Module):
    """
    ConvNeXt-style block: 1x1 expand -> GELU -> 7x7 DWConv -> LayerNorm2d -> 1x1 project -> GELU.
    From P5: 'Each ConvNeXt block consists of a depthwise convolution, layer normalization,
    pointwise convolutions (1x1) and GELU activation.'
    The 7x7 depthwise conv provides larger receptive field than 3x3.
    Uses a smaller expansion ratio to keep parameter count low.
    """
    def __init__(self, channels, expand_ratio=2):
        super().__init__()
        mid_ch = channels * expand_ratio
        self.expand = nn.Conv2d(channels, mid_ch, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(mid_ch, mid_ch, kernel_size=7, padding=3, groups=mid_ch, bias=False)
        self.norm = LayerNorm2d(mid_ch)
        self.project = nn.Conv2d(mid_ch, channels, kernel_size=1, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.expand(x)
        x = self.act(x)
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.project(x)
        x = self.act(x)
        return x

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: ConvNeXt-style leaf (1x1 expand -> GELU -> 7x7 DWConv -> LN -> 1x1 project -> GELU).
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # ConvNeXt-style leaf with 7x7 depthwise conv for larger receptive field
        self.leaf = ConvNeXtLeaf(channels, expand_ratio=2)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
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
    def __init__(self, channels, depth, se_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # SE Block
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.branch(x)
        # Apply SE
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
        
        # Architecture:
        # Stem: 3 -> 48 (BatchNorm kept for stability at input)
        # Stage 1: 48 channels, 32x32 (2 Fractal Res Blocks, depth 2)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 Fractal Res Blocks, depth 1)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        #
        # Key change: FractalBlock leaves now use ConvNeXt-style blocks with
        # 7x7 depthwise convolutions and LayerNorm2d (over spatial dims),
        # replacing the previous 3x3 DWConv + BatchNorm2d leaves.
        # Widths reduced to stay under 5M params while keeping the new leaf structure.
        
        stem_width = 48
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 48 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=2),
            FractalResBlock(stem_width, depth=2),
        )
        
        # Transition 1: 48 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU()
        )
        
        # Stage 2: 96 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2),
            FractalResBlock(96, depth=2),
        )
        
        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU()
        )
        
        # Stage 3: 192 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=1),
            FractalResBlock(192, depth=1),
        )
        
        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        
        # Stage 4: 384 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1),
            FractalResBlock(384, depth=1),
        )
        
        # Global Context Aggregator
        self.gca = nn.Sequential(
            nn.Linear(384, 96),
            nn.GELU(),
            nn.Linear(96, 384),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Linear(384, n_classes)
        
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
        
        # Apply Global Context Attention before pooling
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