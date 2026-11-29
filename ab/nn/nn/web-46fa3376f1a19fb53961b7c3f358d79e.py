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

class RepPointwise(nn.Module):
    """
    RepVGG-style re-parameterizable pointwise (1x1) convolution (P1, P5).
    Training-time: parallel 1x1 branch + depthwise 3x3 branch.
    Inference-time: fused into a single equivalent 3x3 convolution.
    The depthwise branch adds only `channels` parameters (not `9*channels^2`),
    keeping the model light while still giving a richer, better-conditioned
    operator during training.
    """
    def __init__(self, channels, bias=True):
        super(RepPointwise, self).__init__()
        self.in_channels = channels
        self.out_channels = channels
        self.bias = bias
        # 1x1 branch (original pointwise)
        self.conv_1x1 = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)
        # depthwise 3x3 branch (parameter-light identity/skip path)
        self.conv_3x3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                                  groups=channels, bias=bias)
        self.deployed = False

    def get_equivalent_kernel_bias(self):
        k1 = self.conv_1x1.weight  # (C, C, 1, 1)
        k3 = self.conv_3x3.weight  # (C, C, 3, 3) depthwise
        k = torch.zeros(self.out_channels, self.in_channels, 3, 3,
                        dtype=k1.dtype, device=k1.device)
        k[:, :, 1, 1] += k1[:, :, 0, 0]
        k += k3
        if self.bias:
            b = self.conv_1x1.bias + self.conv_3x3.bias
        else:
            b = None
        return k, b

    def switch_to_deploy(self, inplace=False):
        if self.deployed:
            return
        k, b = self.get_equivalent_kernel_bias()
        if inplace:
            self.conv_1x1.weight.data = k
            if self.bias:
                self.conv_1x1.bias.data = b
            self.conv_3x3.weight.data = torch.zeros_like(self.conv_3x3.weight)
            if self.bias:
                self.conv_3x3.bias.data = torch.zeros_like(self.conv_3x3.bias)
        self.deployed = True

    def forward(self, x):
        if self.deployed:
            return F.conv2d(x, self.conv_1x1.weight, self.conv_1x1.bias,
                            padding=1)
        if self.bias:
            return self.conv_1x1(x) + self.conv_3x3(x)
        return self.conv_1x1(x) + self.conv_3x3(x)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> BN -> GELU -> RepPointwise -> BN.
    The pointwise conv is re-parameterizable (RepVGG): parallel 1x1 + depthwise
    3x3 branches at training, fused 3x3 at inference (P1, P5).
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with GELU and BatchNorm
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            RepPointwise(channels, bias=False),
            nn.BatchNorm2d(channels)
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

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes SE (Squeeze-and-Excitation) block for channel attention.
    Uses GELU in the SE gating mechanism for smoother channel re-weighting.
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # SE Block with GELU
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
        
        # Architecture Design (widths trimmed to stay under the 5M parameter
        # budget while keeping the re-parameterizable leaves):
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: RepVGG-style re-parameterization of the pointwise
        # convolution in every FractalBlock leaf (P1, P5). During training each
        # pointwise 1x1 conv runs as a parallel 1x1 + depthwise-3x3 branch, which
        # is a richer, better-conditioned operator (with a light skip path) that
        # helps convergence within a single epoch; at inference it is fused into
        # a single equivalent 3x3 convolution with no extra cost.
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # Transition 3: 256 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        
        # Stage 4: 384 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1),
            FractalResBlock(384, depth=1),
        )
        
        # Global Context Aggregator (GCA)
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
        x_pooled = x.mean(dim=[2, 3])  # (B, C)
        context = self.gca(x_pooled)   # (B, C)
        context = context.view(b, c, 1, 1)
        x = x * context
        
        # Global average pool after attention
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