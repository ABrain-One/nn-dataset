import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        if unwrap:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower(): continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            self.m.head = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

def adaptive_pool_flatten(x):
    if x.ndim == 4: return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3: return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# AMP / Hyperparams
# -------------------------------------------------
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Cross-Attention Fusion Module (Token-level)
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Project query (from backbone A), key/value (from backbone B) to dim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Simple FFN for the attention block
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, q, kv):
        # q: (B, N, C), kv: (B, M, C)
        # N and M can be different (e.g. 49 vs 49)
        
        B, N, C = q.shape
        M = kv.shape[1]
        
        # Project
        q_proj = self.q_proj(q).view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k_proj = self.k_proj(kv).view(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v_proj = self.v_proj(kv).view(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention scores: (B, H, N, M)
        attn = (q_proj @ k_proj.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        
        # Context: (B, H, N, head_dim)
        context = attn @ v_proj
        context = context.permute(0, 2, 1, 3).reshape(B, N, C)
        
        # Output projection
        out = self.out_proj(context)
        
        # Residual + Norm
        out = self.norm1(out + q)
        
        # FFN
        ffn_out = self.ffn(out)
        out = self.norm2(out + ffn_out)
        
        return out

# -------------------------------------------------
# Net (Multi-Scale Cross-Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_CrossAttention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet-V2-S (Strong semantic features)
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # Backbone B: EfficientNet-B0 (Different scale, complementary features)
        self.backbone_b = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # Fusion Module
        # We will project features to a common dim, e.g., 512.
        self.dim = 512
        
        # We need to know the output dims of the backbones after adaptive_pool_flatten.
        # EfficientNet-V2-S: 1280
        # EfficientNet-B0: 1280
        # We will project both to a common dim, e.g., 512.
        
        self.proj_a = nn.Linear(1280, self.dim)
        self.proj_b = nn.Linear(1280, self.dim)
        
        # Cross-Attention Fusion
        # We treat the flattened features as a single token sequence of length 1?
        # No, for cross-attention to be meaningful, we need spatial structure.
        # However, the backbones output spatial maps.
        # EfficientNet-V2-S outputs (B, 1280, H, W).
        # EfficientNet-B0 outputs (B, 1280, H, W).
        
        # To use CrossAttentionFusion effectively, we should keep spatial dims or flatten to tokens.
        # Let's flatten to tokens (B, H*W, C).
        
        self.fusion = CrossAttentionFusion(self.dim, num_heads=8, dropout=dropout_prob)
        
        # Classifier Head with Dropout
        self.head = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(self.dim, out_shape[0])
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Extract spatial features from backbones
        # backbone_a(x) returns (B, C, H, W)
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Ensure spatial dims are reasonable for tokenization
        # If H, W are small, H*W is small.
        
        # Project to common dim
        # feat_a: (B, 1280, H, W) -> (B, H*W, 1280) -> (B, H*W, 512)
        B, C, H, W = feat_a.shape
        feat_a_flat = feat_a.flatten(2).transpose(1, 2) # (B, H*W, 1280)
        feat_a_proj = self.proj_a(feat_a_flat) # (B, H*W, 512)
        
        # feat_b: (B, 1280, H, W) -> (B, H*W, 1280) -> (B, H*W, 512)
        # Note: H, W might differ slightly between V2-S and B0?
        # EfficientNet-V2-S: Input 256 -> Output 8x8?
        # EfficientNet-B0: Input 256 -> Output 8x8?
        # Usually they are similar. If not, we need to interpolate.
        
        B_b, C_b, H_b, W_b = feat_b.shape
        if (H_b, W_b) != (H, W):
            feat_b = F.interpolate(feat_b, size=(H, W), mode='bilinear', align_corners=False)
            B_b, C_b, H_b, W_b = feat_b.shape
            
        feat_b_flat = feat_b.flatten(2).transpose(1, 2) # (B, H*W, 1280)
        feat_b_proj = self.proj_b(feat_b_flat) # (B, H*W, 512)
        
        # Cross-Attention Fusion
        # Query from A, Key/Value from B
        fused = self.fusion(feat_a_proj, feat_b_proj) # (B, H*W, 512)
        
        # Pool to get global representation
        fused_global = fused.mean(dim=1) # (B, 512)
        
        if is_probing:
            return fused_global
            
        return self.head(fused_global)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        base_lr = prm['lr']
        momentum = prm['momentum']
        
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())
        
        backbone_ids = {id(p) for p in backbone_params}
        new_params = [p for p in new_params if id(p) not in backbone_ids]

        self.optimizer = torch.optim.SGD(
            [
                {'params': backbone_params, 'lr': base_lr},
                {'params': new_params, 'lr': base_lr * 5.0}
            ],
            momentum=momentum,
            weight_decay=1e-4
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)
        self._scheduler = None
        self._global_step = 0

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        if self._scheduler is None:
            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)
            
            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                if current_step >= total_steps:
                    return 0.0
                progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                import math
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            
            self._scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(inputs)
                    loss = self.criterion(outputs, labels)

                if not torch.isfinite(loss):
                    continue

                if self.use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.parameters(), 3.0)
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.parameters(), 3.0)
                    self.optimizer.step()
                
                self._scheduler.step()
                self._global_step += 1
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

TOTAL_EPOCHS = 1