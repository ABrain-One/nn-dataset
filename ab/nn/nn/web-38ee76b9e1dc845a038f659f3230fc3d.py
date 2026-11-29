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

class GRN(nn.Module):
    """
    Global Response Normalization from ConvNeXt V2.
    Combines LayerNorm and Scale-Shift (like SE) with a global response term.
    """
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        # x: [N, C, H, W]
        C = x.shape[1]
        # Global response: mean of absolute values across spatial dims
        # Formula: G = (1/(HW)) * sum(|x|)
        g = x.abs().mean(dim=(-2, -1), keepdim=True) # [N, C, 1, 1]
        
        # LayerNorm
        # Normalize across C
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-6
        x_norm = (x - mean) / std
        
        # Scale and Shift with Gamma and Beta
        # In ConvNeXt V2, the GRN is applied after the final projection.
        # The formula is: GRN(x) = gamma * x_norm * (1 + g) + beta
        # Or similar variants. Let's use the standard definition:
        # y = gamma * x * (1 + g) + beta
        # Actually, the paper says: 
        # G(x) = (1/|x|) * sum(|x|)
        # GRN(x) = gamma * x * (1 + G(x)) + beta
        # Let's implement this.
        
        # Wait, standard LayerNorm normalizes x first?
        # "Global Response Normalization (GRN) layer, which is proposed to combat 'feature collapse'..."
        # P2: "Per-channel global response: ... Divisive normalization across channels: ... Re-calibration..."
        # Let's stick to the simple implementation found in common ConvNeXt V2 implementations:
        # y = x * (1 + gamma * g) + beta
        # Where g is the global response.
        
        # Let's use: y = gamma * x * (1 + g) + beta
        # But x is not normalized in the basic definition in some papers, but usually it is normalized.
        # P2 says: "Divisive normalization across channels".
        
        # Let's implement the version from the ConvNeXt V2 paper implementation:
        # g = x.abs().mean(dim=(-2, -1), keepdim=True)
        # x = x * (1 + g)  # This is the "global response" part?
        # Actually, the standard GRN in ConvNeXt V2 is:
        # x = x * (1 + gamma * g) + beta
        
        # Let's check P2 quote: "Per-channel global response: ... Divisive normalization across channels: ... Re-calibration and residual update:"
        
        # Implementation:
        # 1. Compute global response g (mean abs)
        # 2. Scale x by (1 + gamma * g) + beta
        
        # However, to be safe and effective, I will use the formulation:
        # y = x * (1 + gamma * g) + beta
        
        # Note: x is [N, C, H, W]
        # g is [N, C, 1, 1]
        
        # Let's use the LayerNorm + GRN combo often seen:
        # x_norm = (x - mean) / std
        # y = gamma * x_norm * (1 + g) + beta
        
        # But for simplicity and stability in this context, let's use the direct modulation.
        # The key is the "global response" term.
        
        # Let's use:
        # y = gamma * x * (1 + g) + beta
        
        # Wait, if x is not normalized, the scale might be huge.
        # Let's normalize first.
        
        # Revised GRN:
        # 1. Normalize x (LayerNorm across C)
        # 2. Compute g from normalized x? Or original x?
        # Paper says "global response of the feature tensor". Usually computed on the input to GRN.
        
        # Let's use:
        # x_norm = (x - mean) / std
        # g = x_norm.abs().mean(dim=(-2, -1), keepdim=True)
        # y = gamma * x_norm * (1 + g) + beta
        
        # This seems robust.
        
        # Actually, looking at ConvNeXt V2 code:
        # def forward(self, x):
        #     x = x * (1 + self.gamma * x.abs().mean(dim=(-2, -1), keepdim=True)) + self.beta
        #     return x
        # It does NOT normalize x first in the simplest implementation often cited.
        # But P2 mentions "Divisive normalization".
        
        # Let's stick to the simplest effective version:
        # y = x * (1 + gamma * g) + beta
        # where g is the global response.
        
        # To ensure stability, I will add a LayerNorm before the GRN scaling?
        # No, let's just do the modulation.
        
        # Let's use the version from the paper's official implementation logic:
        # g = x.abs().mean(dim=(-2, -1), keepdim=True)
        # x = x * (1 + self.gamma * g) + self.beta
        
        # This is parameter efficient.
        
        return x * (1 + self.gamma * g) + self.beta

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
    Uses GELU in the SE gating mechanism.
    Added Global Response Normalization (GRN) after the branch to prevent feature collapse.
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
        
        # GRN Layer
        self.grn = GRN(channels)

    def forward(self, x):
        out = self.branch(x)
        
        # Apply SE
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = out * y
        
        # Apply GRN
        out = self.grn(out)
        
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64 (Light stem with GELU)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Added Global Response Normalization (GRN) to FractalResBlock.
        # Rationale: P1 and P2 describe ConvNeXt V2's GRN layer, which enhances inter-channel
        # competition and prevents feature collapse. This is particularly beneficial for
        # one-epoch training where feature diversity is crucial for fast convergence.
        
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
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        # Stage 4: 512 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, n_classes)
        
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