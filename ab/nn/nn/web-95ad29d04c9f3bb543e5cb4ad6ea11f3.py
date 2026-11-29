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

class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channel axis of an NCHW tensor."""
    def __init__(self, num_channels, eps=1e-6):
        super().__init__(num_channels, eps=eps)

    def forward(self, X):
        return super().forward(X.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class ConvNeXtLeaf(nn.Module):
    """
    ConvNeXt-style leaf unit:
    Depthwise 7x7 -> LayerNorm -> 1x1 expand (4x) -> GELU -> 1x1 project -> LayerScale -> DropPath.
    """
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.norm = LayerNorm2d(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))
        self.drop_prob = drop_prob

    def forward(self, X):
        Y = self.norm(self.dwconv(X))
        Y = Y.permute(0, 2, 3, 1)
        Y = self.pwconv2(F.gelu(self.pwconv1(Y)))
        Y = (self.gamma * Y).permute(0, 3, 1, 2)
        return DropPath(self.drop_prob)(Y)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: ConvNeXt Leaf (DW 7x7, LN, Inverted Bottleneck 4x, GELU).
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Leaf is the ConvNeXt block
        self.conv = ConvNeXtLeaf(channels, drop_prob=dropout_prob)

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
        
        # Architecture Design:
        # Stem: 3 -> 32 (Patchify 4x4 stride 4)
        # Stage 1: 32 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 2: 64 channels, 4x4 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 128 channels, 2x2 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 256 channels, 1x1 (1 Fractal Res Block, depth 2)
        
        # Key Modification: Adopt ConvNeXt block design (Depthwise 7x7, LayerNorm, Inverted Bottleneck 4x).
        # Rationale: P1 and P4 show ConvNeXt modernizes CNNs via depthwise 7x7, LayerNorm, and inverted bottleneck.
        # To stay under 5M params, we use reduced widths (32, 64, 128, 256) and depth 2 fractal blocks.
        # Stage 4 is reduced to 1 block to save parameters.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=4, stride=4, bias=False),
            LayerNorm2d(32)
        )
        
        # Stage 1: 32 channels, 8x8
        self.stage1 = nn.Sequential(
            FractalResBlock(32, depth=2),
            FractalResBlock(32, depth=2),
        )
        
        # Transition 1: 32 -> 64, 8x8 -> 4x4
        self.trans1 = nn.Sequential(
            LayerNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=2, stride=2, bias=False)
        )
        
        # Stage 2: 64 channels, 4x4
        self.stage2 = nn.Sequential(
            FractalResBlock(64, depth=2),
            FractalResBlock(64, depth=2),
        )
        
        # Transition 2: 64 -> 128, 4x4 -> 2x2
        self.trans2 = nn.Sequential(
            LayerNorm2d(64),
            nn.Conv2d(64, 128, kernel_size=2, stride=2, bias=False)
        )
        
        # Stage 3: 128 channels, 2x2
        self.stage3 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 3: 128 -> 256, 2x2 -> 1x1
        self.trans3 = nn.Sequential(
            LayerNorm2d(128),
            nn.Conv2d(128, 256, kernel_size=2, stride=2, bias=False)
        )
        
        # Stage 4: 256 channels, 1x1
        # Reduced to 1 block to fit under parameter limit
        self.stage4 = nn.Sequential(
            FractalResBlock(256, depth=2),
        )
        
        self.final_norm = LayerNorm2d(256)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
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
        x = self.final_norm(x)
        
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