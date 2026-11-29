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
        # GELU chosen for smoothness in the wide expansion layer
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

class InvertedResidual(nn.Module):
    """
    MobileNetV2 Inverted Residual Block.
    Structure: Expand (1x1) -> BN -> GELU -> Depthwise (3x3) -> BN -> GELU -> Project (1x1) -> BN.
    Linear bottleneck: No activation after the final 1x1 projection.
    """
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = (self.stride == 1) and (in_channels == out_channels)
        hidden_dim = int(round(in_channels * expansion))

        self.conv = nn.Sequential(
            # Expand
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            # Project (Linear Bottleneck)
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
            # NO ACTIVATION HERE
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 32
        # Stage 1: 32 channels, 32x32 (Inverted Residuals)
        # Stage 2: 64 channels, 16x16 (Inverted Residuals)
        # Stage 3: 128 channels, 8x8 (Inverted Residuals)
        # Stage 4: 256 channels, 4x4 (Inverted Residuals)
        
        # Key Modification: Replaced the recursive FractalResBlock structure with
        # MobileNetV2 Inverted Residual blocks.
        # Rationale: 
        # 1. P1/P2 describe "Inverted Residuals" where the bottleneck is thin (linear) 
        #    and the intermediate layer is wide (non-linear). 
        # 2. The current model uses a complex recursive fractal structure which may 
        #    have high parameter overhead or complex gradient flow. 
        # 3. Inverted Residuals are proven to be efficient and effective, especially 
        #    with depthwise separable convolutions.
        # 4. "Linear Bottlenecks" (no activation at the end) preserve information better 
        #    in the thin layers, as per P1/P2.
        
        stem_width = 32
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 32 channels, 32x32
        # 2 Inverted Residual blocks with stride 1
        self.stage1 = nn.Sequential(
            InvertedResidual(32, 32, stride=1, expansion=4),
            InvertedResidual(32, 32, stride=1, expansion=4),
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        # Stride 2 Inverted Residual
        self.trans1 = InvertedResidual(32, 64, stride=2, expansion=4)
        
        # Stage 2: 64 channels, 16x16
        # 2 Inverted Residual blocks with stride 1
        self.stage2 = nn.Sequential(
            InvertedResidual(64, 64, stride=1, expansion=4),
            InvertedResidual(64, 64, stride=1, expansion=4),
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        # Stride 2 Inverted Residual
        self.trans2 = InvertedResidual(64, 128, stride=2, expansion=4)
        
        # Stage 3: 128 channels, 8x8
        # 2 Inverted Residual blocks with stride 1
        self.stage3 = nn.Sequential(
            InvertedResidual(128, 128, stride=1, expansion=4),
            InvertedResidual(128, 128, stride=1, expansion=4),
        )
        
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        # Stride 2 Inverted Residual
        self.trans3 = InvertedResidual(128, 256, stride=2, expansion=4)
        
        # Stage 4: 256 channels, 4x4
        # 2 Inverted Residual blocks with stride 1
        self.stage4 = nn.Sequential(
            InvertedResidual(256, 256, stride=1, expansion=4),
            InvertedResidual(256, 256, stride=1, expansion=4),
        )
        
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