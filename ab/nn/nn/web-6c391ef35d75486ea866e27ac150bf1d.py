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
    Uses GELU in the SE gating mechanism.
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

class NextViTBlock(nn.Module):
    """
    Next-ViT Block (NTB) implementation.
    Captures global information using a linear attention mechanism.
    We use a simplified Linear Attention (Hadamard product / element-wise) 
    or standard scaled dot-product if small enough, but Next-ViT uses 
    "Next Transformer Block" which often implies efficient attention.
    For CIFAR-10 (small images), we can afford standard attention on the 
    flattened tokens of the final stage or use a lightweight global attention.
    
    According to P1, Next-ViT uses NCB and NTB. NTB captures global info.
    We implement a standard Multi-Head Self-Attention (MHSA) block with 
    LayerNorm and GELU MLP, as this is the core of the Transformer encoder 
    described in P3 (ViT) and adapted in Next-ViT for efficiency.
    """
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0, drop_rate=0.0):
        super(NextViTBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=drop_rate)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim),
        )
        
    def forward(self, x):
        # x is expected to be (B, N, D)
        identity = x
        # Pre-norm attention
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = identity + attn_out
        
        identity = x
        mlp_out = self.mlp(self.norm2(x))
        x = identity + mlp_out
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks)
        
        # NEW: Hybrid CNN-Transformer design inspired by Next-ViT (P1) and ViT (P3).
        # We keep the efficient CNN backbone (Fractal Blocks) for local features 
        # in Stages 1-3.
        # At Stage 4 (4x4 resolution), we flatten the features into a sequence 
        # of 16 tokens (4x4) and process them with a Next-ViT style Transformer 
        # Block (NTB) to capture global dependencies efficiently.
        # This hybrid approach leverages the inductive biases of CNNs for local 
        # features and the global receptive field of Transformers for high-level 
        # classification, as advocated by Next-ViT for efficient deployment.
        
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
        # Reduced width from 512 to 384 to fit under 5M parameters with Transformer
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        
        # Stage 4: 384 channels, 4x4
        # Instead of just FractalResBlocks, we add a Transformer Block here.
        # The input to this stage is 384 channels, 4x4.
        # We flatten to (B, 16, 384) and apply 1 Next-ViT Block.
        # This captures global context across the 16 spatial locations.
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1),
            FractalResBlock(384, depth=1),
        )
        
        # The Transformer Block operates on the flattened features.
        # We use 1 layer of Next-ViT Block with 4 heads.
        # dim = 384, num_heads = 4, mlp_ratio = 2.0 (to keep params low)
        self.transformer_block = NextViTBlock(dim=384, num_heads=4, mlp_ratio=2.0)
        
        # Classifier
        # After transformer, we have (B, 16, 384).
        # We use Global Average Pooling over the sequence dimension (16 tokens).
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
        
        # Flatten spatial dimensions to create a sequence for the Transformer
        # x shape: (B, 384, 4, 4)
        b, c, h, w = x.size()
        # Reshape to (B, N, D) where N = h*w = 16
        x_seq = x.flatten(2).transpose(1, 2) # (B, 16, 384)
        
        # Apply Next-ViT Block
        x_seq = self.transformer_block(x_seq)
        
        # Global Average Pooling over the sequence dimension
        x = x_seq.mean(dim=1) # (B, 384)
        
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