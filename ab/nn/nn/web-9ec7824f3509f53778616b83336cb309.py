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

class CrossAttentionModule(nn.Module):
    """
    Implements Cross-Attention (Query-Key-Value) to fuse features from two different sources/scales.
    Based on P2 and P3: 'Cross-attention is a neural mechanism that fuses signals from distinct sources using query-key-value interactions'
    and 'Cross-attention connects the encoder and decoder by using the decoder's representations as queries and the encoder's representations as keys and values.'
    """
    def __init__(self, q_in_channels, kv_in_channels, out_channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        
        # Projections for Query (from high-res), Key and Value (from low-res)
        self.q_proj = nn.Conv2d(q_in_channels, out_channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(kv_in_channels, out_channels, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(kv_in_channels, out_channels, kernel_size=1, bias=False)
        
        # Output projection
        self.out_proj = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        
        # LayerNorm for the output (applied on channel dim)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x_query, x_key):
        # x_query: (B, C_q, H_q, W_q)
        # x_key:   (B, C_k, H_k, W_k)
        
        b, c_q, h_q, w_q = x_query.size()
        _, c_k, h_k, w_k = x_key.size()
        
        # Project to out_channels
        q = self.q_proj(x_query) # (B, C_out, H_q, W_q)
        k = self.k_proj(x_key)   # (B, C_out, H_k, W_k)
        v = self.v_proj(x_key)   # (B, C_out, H_k, W_k)
        
        # Reshape to (B, N, C_out) using reshape to ensure safety
        q = q.reshape(b, -1, h_q * w_q) # (B, N_q, C_out)
        k = k.reshape(b, -1, h_k * w_k) # (B, N_k, C_out)
        v = v.reshape(b, -1, h_k * w_k) # (B, N_k, C_out)
        
        # Split heads: (B, N, C_out) -> (B, N, H, D) -> (B, H, N, D)
        # Use reshape instead of view to handle non-contiguous tensors safely
        q = q.reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2) # (B, H, N_q, D)
        k = k.reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2) # (B, H, N_k, D)
        v = v.reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2) # (B, H, N_k, D)
        
        # Scaled Dot Product Attention
        # We need to compute Q @ K^T.
        # Q is (B, H, N_q, D)
        # K is (B, H, N_k, D)
        # We want (B, H, N_q, N_k)
        
        # bmm requires 3D tensors. We can use baddbmm or loop, or reshape to (B*H, N, D).
        # Reshaping to (B*H, N, D) is efficient.
        
        q_flat = q.reshape(b * self.num_heads, -1, self.head_dim) # (BH, N_q, D)
        k_flat = k.reshape(b * self.num_heads, -1, self.head_dim) # (BH, N_k, D)
        v_flat = v.reshape(b * self.num_heads, -1, self.head_dim) # (BH, N_k, D)
        
        scale = self.head_dim ** 0.5
        # attn = Q @ K^T / scale
        attn = torch.bmm(q_flat, k_flat.transpose(1, 2)) / scale # (BH, N_q, N_k)
        attn = F.softmax(attn, dim=-1)
        
        # Weighted Sum: attn @ V
        out = torch.bmm(attn, v_flat) # (BH, N_q, D)
        
        # Reshape back to (B, H, N_q, D)
        out = out.reshape(b, self.num_heads, -1, self.head_dim)
        
        # Merge heads: (B, H, N_q, D) -> (B, N_q, H*D)
        out = out.transpose(1, 2).reshape(b, -1, h_q * w_q) # (B, N_q, C_out)
        
        # Project back to spatial: (B, N_q, C_out) -> (B, C_out, H_q, W_q)
        out = out.reshape(b, -1, h_q, w_q)
        
        # Output Projection
        out = self.out_proj(out)
        
        # LayerNorm (applied on channel dimension)
        out = out.permute(0, 2, 3, 1) # (B, H, W, C)
        out = self.norm(out)
        out = out.permute(0, 3, 1, 2) # (B, C, H, W)
        
        return out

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
        
        # Modification: Integration of Cross-Attention Head.
        # Fuses Stage 4 (Query) and Stage 3 (Key/Value) to refine final features.
        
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
        
        # Cross-Attention Head
        # Query: Stage 4 (512 channels)
        # Key/Value: Stage 3 (256 channels)
        # Output: 512 channels
        self.cross_attn_head = CrossAttentionModule(
            q_in_channels=512,
            kv_in_channels=256,
            out_channels=512,
            num_heads=8
        )
        
        # Classifier
        self.classifier = nn.Linear(512, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x_stage2 = self.stage2(x)
        x = self.trans2(x_stage2)
        x_stage3 = self.stage3(x)
        x = self.trans3(x_stage3)
        x_stage4 = self.stage4(x)
        
        # Apply Cross-Attention: Query from Stage 4, Key/Value from Stage 3
        # x_stage4: (B, 512, 4, 4)
        # x_stage3: (B, 256, 8, 8)
        x_refined = self.cross_attn_head(x_stage4, x_stage3)
        
        # Add residual connection
        x_final = x_refined + x_stage4
        
        # Global Average Pooling
        x_final = x_final.mean(dim=[2, 3])
        
        # Classification
        x_final = self.classifier(x_final)
        return x_final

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