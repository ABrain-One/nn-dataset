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
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Modification: Introduced a Multi-Head Self-Attention (MHSA) layer after Stage 4.
        # Rationale: While the fractal blocks provide strong local feature extraction via
        # recursive depthwise convolutions, they lack a mechanism for long-range spatial
        # interaction. Recent research (e.g., Swin Transformer, PVT) indicates that
        # integrating attention mechanisms significantly improves performance by allowing
        # the model to model global dependencies. We add a lightweight MHSA block at the
        # bottleneck (4x4 resolution) to capture global context before classification.
        
        # To stay within the 5M parameter limit while adding the Transformer block,
        # we slightly reduce the channel width in the final stage from 512 to 448.
        # This keeps the attention mechanism efficient (16 tokens) and ensures the
        # total parameter count remains below the limit.
        
        stem_width = 64
        stage2_width = 128
        stage3_width = 256
        stage4_width = 448  # Reduced from 512 to accommodate MHSA params
        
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
            nn.Conv2d(stem_width, stage2_width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage2_width),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(stage2_width, depth=2),
            FractalResBlock(stage2_width, depth=2),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(stage2_width, stage3_width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage3_width),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(stage3_width, depth=2),
            FractalResBlock(stage3_width, depth=2),
        )
        
        # Transition 3: 256 -> 448, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(stage3_width, stage4_width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage4_width),
            nn.GELU()
        )
        
        # Stage 4: 448 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(stage4_width, depth=1),
            FractalResBlock(stage4_width, depth=1),
        )
        
        # NEW: Multi-Head Self-Attention Layer
        # Applied to the 4x4 feature map.
        # We flatten the spatial dimensions to create a sequence of tokens.
        # Sequence length L = 4*4 = 16.
        # Embedding dimension D = 448.
        # Number of heads H = 8. Head dimension d_k = 448/8 = 56.
        # This is computationally feasible (16*16*448) and allows global context modeling.
        
        self.mhsa = nn.MultiheadAttention(
            embed_dim=stage4_width,
            num_heads=8,
            batch_first=True
        )
        
        # LayerNorm for stability after attention
        self.ln_attn = nn.LayerNorm(stage4_width)
        
        # Feed Forward Network inside the Transformer block
        # Standard FFN: Linear -> GELU -> Linear
        # Expansion ratio 2x to keep parameters low.
        self.ffn = nn.Sequential(
            nn.Linear(stage4_width, stage4_width * 2),
            nn.GELU(),
            nn.Linear(stage4_width * 2, stage4_width)
        )
        self.ln_ffn = nn.LayerNorm(stage4_width)
        
        # Classifier
        self.classifier = nn.Linear(stage4_width, n_classes)
        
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
        
        # Prepare for Transformer Block
        # x shape: (B, 448, 4, 4)
        b, c, h, w = x.size()
        
        # Flatten spatial dimensions to tokens
        # x: (B, 448, 16) -> (B, 16, 448)
        x = x.flatten(2)
        x = x.permute(0, 2, 1)
        
        # Pre-norm Transformer Block
        # 1. Self-Attention
        attn_out, _ = self.mhsa(x, x, x)
        x = self.ln_attn(x + attn_out)
        
        # 2. Feed Forward
        ffn_out = self.ffn(x)
        x = self.ln_ffn(x + ffn_out)
        
        # Global Average Pooling over tokens
        x = x.mean(dim=1)
        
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