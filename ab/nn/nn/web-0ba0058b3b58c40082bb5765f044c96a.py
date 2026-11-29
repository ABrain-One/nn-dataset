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

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with GELU and BatchNorm
        # GELU chosen over SiLU for better gradient flow and stability (P1, P2)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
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

class RepConv(nn.Module):
    """
    RepVGG-style RepConv block (P1, P3).
    During training: 1x1 -> 3x3 -> 1x1 (sequential) + Identity (if same dims).
    This provides multi-branch capacity during training for better convergence.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(RepConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Training-time branches
        # 1x1 conv to change channels
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False)
        # 3x3 depthwise conv for spatial mixing (groups=out_channels to save params)
        # This is a key efficiency modification: using depthwise for the 3x3 part
        # keeps parameter count low while retaining the multi-branch structure concept.
        self.conv3x3 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, groups=out_channels, bias=False)
        # 1x1 pointwise to finalize
        self.conv1x1_2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        
        # Identity branch if dimensions match
        self.use_identity = (in_channels == out_channels and stride == 1)
        self.identity = nn.Identity() if self.use_identity else None
        
        # Fused conv for inference (placeholder)
        self.fused_conv = None

    def forward(self, x):
        # Always use the multi-branch training path for this task
        # since we are training from scratch for one epoch.
        out = self.conv1x1(x)
        out = self.conv3x3(out)
        out = self.conv1x1_2(out)
        
        if self.use_identity:
            out = out + self.identity(x)
            
        out = self.bn(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 48 (RepConv-style)
        # Stage 1: 48 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Replaced standard Conv-BN-GELU transitions with RepConv blocks.
        # Rationale: P1 and P3 describe RepConv as a multi-branch structure.
        # To stay under the 5M parameter limit, the 3x3 component in RepConv 
        # uses depthwise convolution (groups=C) instead of full convolution.
        # This retains the multi-branch training topology (1x1 -> 3x3DW -> 1x1)
        # which aids convergence, while significantly reducing parameter count
        # compared to the original 64->128->256->512 width scheme.
        
        stem_width = 48
        
        # Stem: RepConv 3 -> 48
        self.stem = RepConv(c_in, stem_width, kernel_size=3, stride=1, padding=1)
        
        # Stage 1: 48 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 48 -> 96, 32x32 -> 16x16 (RepConv with stride 2)
        self.trans1 = RepConv(stem_width, 96, kernel_size=3, stride=2, padding=1)
        
        # Stage 2: 96 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2),
            FractalResBlock(96, depth=2),
        )
        
        # Transition 2: 96 -> 192, 16x16 -> 8x8 (RepConv with stride 2)
        self.trans2 = RepConv(96, 192, kernel_size=3, stride=2, padding=1)
        
        # Stage 3: 192 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=2),
            FractalResBlock(192, depth=2),
        )
        
        # Transition 3: 192 -> 384, 8x8 -> 4x4 (RepConv with stride 2)
        self.trans3 = RepConv(192, 384, kernel_size=3, stride=2, padding=1)
        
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