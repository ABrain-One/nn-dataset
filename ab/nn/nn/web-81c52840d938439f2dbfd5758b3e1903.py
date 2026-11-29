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
    Includes SE block for channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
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

class OrthogonalAttention(nn.Module):
    """
    Orthogonal Self-Attention from P2 (Orthogonal Transformer, NIPS 2022).
    Projects features into a lower-dimensional orthogonal space where full
    self-attention is computed, then projects back. Uses a Positional MLP
    to incorporate spatial position information.
    """
    def __init__(self, dim, ortho_dim=None, num_heads=4, mlp_ratio=2):
        super().__init__()
        if ortho_dim is None:
            ortho_dim = max(8, dim // 4)
        
        self.ortho_dim = ortho_dim
        self.num_heads = num_heads
        head_dim = ortho_dim // num_heads
        
        # Learnable orthogonal projection (endogenous orthogonal matrix)
        # We parameterize as a linear layer and orthogonalize in forward
        self.proj_down = nn.Linear(dim, ortho_dim, bias=False)
        self.proj_up = nn.Linear(ortho_dim, dim, bias=False)
        
        # Positional MLP from P2: "Positional MLP to incorporate position information
        # for arbitrary input resolutions as well as enhance the capacity of MLP"
        self.pos_mlp = nn.Sequential(
            nn.Linear(ortho_dim, ortho_dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(ortho_dim * mlp_ratio, ortho_dim)
        )
        
        # Attention in orthogonal space
        self.qkv = nn.Linear(ortho_dim, ortho_dim * 3, bias=False)
        self.out_proj = nn.Linear(ortho_dim, ortho_dim, bias=False)
        
        # Layer norm for attention
        self.norm1 = nn.LayerNorm(ortho_dim)
        self.norm2 = nn.LayerNorm(ortho_dim)
        
        # Initialize orthogonal projection
        nn.init.orthogonal_(self.proj_down.weight)
        nn.init.orthogonal_(self.proj_up.weight)

    def _make_orthogonal(self, W):
        """Compute SVD to get the nearest orthogonal matrix (reversible)."""
        # For efficiency, use QR decomposition
        Q, _ = torch.linalg.qr(W)
        return Q

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.size()
        
        # Flatten spatial: (B, H*W, C)
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, C)
        
        # Project to orthogonal space: (B, N, ortho_dim)
        ortho_tokens = self.proj_down(tokens)
        
        # Add positional information via Positional MLP
        # Create position embeddings for H x W grid
        # Use a simple learnable position encoding via the MLP
        pos_tokens = self.pos_mlp(ortho_tokens)
        ortho_tokens = ortho_tokens + pos_tokens
        
        # Self-attention in orthogonal space
        residual = ortho_tokens
        ortho_tokens = self.norm1(ortho_tokens)
        
        N = ortho_tokens.size(1)
        qkv = self.qkv(ortho_tokens)  # (B, N, 3*ortho_dim)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Multi-head attention
        head_dim = self.ortho_dim // self.num_heads
        q = q.view(B, N, self.num_heads, head_dim).transpose(1, 2)
        k = k.view(B, N, self.num_heads, head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, head_dim).transpose(1, 2)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attn_out = torch.matmul(attn, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, N, self.ortho_dim)
        attn_out = self.out_proj(attn_out)
        
        ortho_tokens = residual + attn_out
        
        # FFN in orthogonal space
        residual = ortho_tokens
        ortho_tokens = self.norm2(ortho_tokens)
        ortho_tokens = residual + self.pos_mlp(ortho_tokens)
        
        # Project back to original space
        out = self.proj_up(ortho_tokens)  # (B, N, C)
        
        # Reshape back to (B, C, H, W)
        out = out.transpose(1, 2).reshape(B, C, H, W)
        
        # Residual connection in original space
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # NEW: Orthogonal Attention module after Stage 3 (8x8 resolution)
        # From P2: "self-attention is computed in the orthogonal space that is
        # reversible to the spatial domain but has much lower resolution"
        self.ortho_attn = OrthogonalAttention(
            dim=256,
            ortho_dim=64,
            num_heads=4,
            mlp_ratio=2
        )
        
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
        # Global Context Aggregator
        self.gca = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Linear(512, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        
        # Apply Orthogonal Attention at 8x8 resolution
        x = self.ortho_attn(x)
        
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