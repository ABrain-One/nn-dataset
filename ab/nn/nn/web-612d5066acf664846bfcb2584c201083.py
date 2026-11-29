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

class DepthAttentionGate(nn.Module):
    """
    Attention Residuals (P3): Learned pseudo-query attends over cached stage
    representations to perform content-dependent depth aggregation.
    
    Each cached representation may have a different channel dimension.
    We project each to a common reduced dimension before computing attention.
    """
    def __init__(self, input_channels: int, cached_channels: List[int], reduction: int = 4):
        super().__init__()
        self.input_channels = input_channels
        self.cached_channels = cached_channels
        self.reduction = reduction
        common_dim = max(1, input_channels // reduction)
        self.common_dim = common_dim
        
        # Project each cached representation (which may have different C) to common_dim
        self.cache_projs = nn.ModuleList([
            nn.Linear(c, common_dim) for c in cached_channels
        ])
        
        # Project current representation to common_dim for keys/values
        self.cur_key_proj = nn.Linear(input_channels, common_dim)
        self.cur_val_proj = nn.Linear(input_channels, common_dim)
        
        # Learned pseudo-query in common_dim space, initialized to zero
        self.query = nn.Parameter(torch.zeros(1, common_dim))
        
        # Output projection back to input_channels
        self.out_proj = nn.Linear(common_dim, input_channels)
        
        self.rms_norm = nn.LayerNorm(common_dim)
        
        # Store number of cached items
        self.num_cached = len(cached_channels)

    def forward(self, current: torch.Tensor, cached: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            current: Current stage output (B, C_cur, H, W)
            cached: List of previously cached stage representations (each B, C_i, H_i, W_i)
        Returns:
            Aggregated tensor (B, C_cur, H, W)
        """
        b, c, h, w = current.size()
        
        # Global average pool current to channel vector
        cur_pooled = current.mean(dim=[2, 3])  # (B, C_cur)
        
        # Project current to common dim
        cur_key = self.cur_key_proj(cur_pooled)  # (B, common_dim)
        cur_val = self.cur_val_proj(cur_pooled)  # (B, common_dim)
        
        # Project each cached representation to common dim
        projected_caches = []
        for i, cached_repr in enumerate(cached):
            # Global average pool the cached representation
            cached_pooled = cached_repr.mean(dim=[2, 3])  # (B, C_i)
            # Project to common dim
            proj = self.cache_projs[i](cached_pooled)  # (B, common_dim)
            projected_caches.append(proj)
        
        # Stack all: current + cached = (B, N+1, common_dim)
        all_keys = torch.stack([cur_key] + projected_caches, dim=1)  # (B, N+1, common_dim)
        all_vals = torch.stack([cur_val] + [self.cache_projs[i](cached[i].mean(dim=[2,3])) for i in range(len(cached))], dim=1)  # (B, N+1, common_dim)
        
        # RMSNorm
        all_keys = self.rms_norm(all_keys)
        all_vals = self.rms_norm(all_vals)
        
        # Query: broadcast learned query (1, common_dim) -> (B, 1, common_dim)
        q = self.query.expand(b, 1, self.common_dim)
        
        # Attention scores: (B, 1, N+1)
        scores = torch.bmm(q, all_keys.transpose(1, 2)) / (self.common_dim ** 0.5)
        
        # Softmax over depth dimension
        attn_weights = F.softmax(scores, dim=-1)  # (B, 1, N+1)
        
        # Weighted sum: (B, 1, common_dim)
        context = torch.bmm(attn_weights, all_vals).squeeze(1)  # (B, common_dim)
        
        # Project back to full channels
        context = self.out_proj(context)  # (B, C_cur)
        
        # Reshape and broadcast to spatial dimensions
        context = context.view(b, c, 1, 1)
        
        # Combine: current + attention-gated context
        return current + context


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design with Attention Residuals:
        # Stem: 3 -> 64
        # Stage 1: 64 ch, 32x32 (3 blocks, depth 3)
        # Stage 2: 128 ch, 16x16 (2 blocks, depth 2)
        # Stage 3: 256 ch, 8x8 (2 blocks, depth 2)
        # Stage 4: 512 ch, 4x4 (2 blocks, depth 1)
        #
        # KEY INNOVATION: After each stage, we cache the output and use
        # DepthAttentionGate to perform learned attention-based aggregation
        # over all preceding stage representations. This implements the
        # "Block Attention Residuals" from P3, replacing fixed residual
        # accumulation with content-dependent depth retrieval.
        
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
        
        # Attention Residual Gates (P3): One per stage after the first.
        # Each gate attends over all previously cached stage representations.
        # Cached channels differ per stage, so we use per-cache projections.
        
        # Gate after Stage 1: attends over [stem(64)]
        self.gate1 = DepthAttentionGate(input_channels=64, cached_channels=[64], reduction=4)
        
        # Gate after Stage 2: attends over [stem(64), stage1(64)]
        self.gate2 = DepthAttentionGate(input_channels=128, cached_channels=[64, 64], reduction=4)
        
        # Gate after Stage 3: attends over [stem(64), stage1(64), stage2(128)]
        self.gate3 = DepthAttentionGate(input_channels=256, cached_channels=[64, 64, 128], reduction=4)
        
        # Gate after Stage 4: attends over [stem(64), stage1(64), stage2(128), stage3(256)]
        self.gate4 = DepthAttentionGate(input_channels=512, cached_channels=[64, 64, 128, 256], reduction=4)
        
        # Classifier
        self.classifier = nn.Linear(512, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        
        # Cache stem output for depth attention
        cache = [x]
        
        # Stage 1
        x = self.stage1(x)
        x = self.gate1(x, cache)
        cache.append(x)
        
        # Transition to Stage 2
        x = self.trans1(x)
        
        # Stage 2
        x = self.stage2(x)
        x = self.gate2(x, cache)
        cache.append(x)
        
        # Transition to Stage 3
        x = self.trans2(x)
        
        # Stage 3
        x = self.stage3(x)
        x = self.gate3(x, cache)
        cache.append(x)
        
        # Transition to Stage 4
        x = self.trans3(x)
        
        # Stage 4
        x = self.stage4(x)
        x = self.gate4(x, cache)
        
        # Global average pool and classify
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