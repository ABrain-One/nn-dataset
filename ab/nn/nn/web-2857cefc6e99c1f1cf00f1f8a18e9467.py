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

class ConvNeXtLeaf(nn.Module):
    """
    ConvNeXt-style inverted-bottleneck leaf (P1, P2, P3).
    Order follows the ConvNeXt block body:
      depthwise 7x7 (spatial mixing) -> expand 1x1 -> GELU -> project 1x1
    A learnable per-channel LayerScale (P1) closes the leaf.
    The expand ratio mirrors the Transformer FFN / ConvNeXt inverted
    bottleneck (P2 Step 4, P3 "Inverted Bottleneck Blocks").
    """
    def __init__(self, channels: int, expand_ratio: int = 2):
        super().__init__()
        channels = int(channels)
        exp = channels * expand_ratio
        # 7x7 depthwise conv for a wider local receptive field (P2)
        self.dw = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False)
        # Inverted bottleneck: expand -> GELU -> project
        self.expand = nn.Conv2d(channels, exp, kernel_size=1, bias=False)
        self.gelu = nn.GELU()
        self.project = nn.Conv2d(exp, channels, kernel_size=1, bias=False)
        # Learnable per-channel layer scale (P1)
        self.layer_scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 1e-6)

    def forward(self, x):
        x = self.dw(x)
        x = self.expand(x)
        x = self.gelu(x)
        x = self.project(x)
        x = x * self.layer_scale
        return x

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: a ConvNeXt-style inverted-bottleneck leaf (7x7 dw + MLP + LayerScale).
    Recursive case: splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, expand_ratio: int = 2):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit (ConvNeXt-style)
        self.conv = ConvNeXtLeaf(channels, expand_ratio=expand_ratio)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, expand_ratio)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class GRN(nn.Module):
    """
    Global Response Normalization from ConvNeXt V2 (P4, P5).
    Provides inter-channel lateral inhibition to prevent channel domination
    and feature collapse: GRN(x) = gamma * (x - mean(x)) + beta.
    """
    def __init__(self, channels: int):
        super().__init__()
        channels = int(channels)
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        # Per-channel global response (mean over spatial dimensions)
        global_response = x.mean(dim=[2, 3], keepdim=True)
        x = x - global_response
        return self.gamma * x + self.beta

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Replaces the SE channel-attention with the ConvNeXt V2 GRN layer.
    """
    def __init__(self, channels, depth, expand_ratio=2):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0, expand_ratio=expand_ratio)
        self.drop_path = DropPath(0.0)
        # GRN (ConvNeXt V2) instead of SE
        self.grn = GRN(channels)

    def forward(self, x):
        out = self.branch(x)
        out = self.grn(out)
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10

        # Architecture Design (ConvNeXt-modernized fractal, compact):
        # Stem: 3 -> 48 (light stem, GELU)
        # Stage 1: 48 channels, 32x32 (2 Fractal Res Blocks, depth 2)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 Fractal Res Blocks, depth 1)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        #
        # Key changes vs. the 79.91% baseline:
        # 1) Leaf replaced by a ConvNeXt inverted-bottleneck (7x7 dw + MLP + LayerScale).
        # 2) SE channel attention replaced by ConvNeXt V2 Global Response Normalization.
        #
        # The fractal recursion multiplies the (heavier) leaf, so we keep the
        # channel ladder modest (48/96/192/384), use a compact expand ratio of 2,
        # and taper the fractal depth (2/2/1/1) to stay under the 5M parameter limit.

        stem_width = 48

        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )

        # Stage 1: 48 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=2, expand_ratio=2),
            FractalResBlock(stem_width, depth=2, expand_ratio=2),
        )

        # Transition 1: 48 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU()
        )

        # Stage 2: 96 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2, expand_ratio=2),
            FractalResBlock(96, depth=2, expand_ratio=2),
        )

        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU()
        )

        # Stage 3: 192 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=1, expand_ratio=2),
            FractalResBlock(192, depth=1, expand_ratio=2),
        )

        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )

        # Stage 4: 384 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1, expand_ratio=2),
            FractalResBlock(384, depth=1, expand_ratio=2),
        )

        # Global Context Aggregator head (kept from the best baseline)
        self.gca = nn.Sequential(
            nn.Linear(384, 96),
            nn.GELU(),
            nn.Linear(96, 384),
            nn.Sigmoid()
        )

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