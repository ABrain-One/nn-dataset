import torch
import torch.nn as nn
import numpy as np
import gc
import math
import torchvision
from torch.nn import MaxPool2d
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
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# New Architectural Components: Cross-Attention Fusion
# -------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Fuses features from two backbones using Cross-Attention.
    Backbone A provides Query (Q), Backbone B provides Key (K) and Value (V).
    This allows the strong semantic features of A to be refined by the contextual features of B.
    """
    def __init__(self, dim, num_heads=8, dropout=0.2):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Projections
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
    def forward(self, feat_a, feat_b):
        # feat_a: (B, D) - Query source
        # feat_b: (B, D) - Key/Value source
        
        # We treat these as sequences of length 1 for attention mechanics,
        # but effectively this is a bilinear interaction with learned gating/projection.
        # To make it a true "attention" mechanism that can be extended, we expand to (B, 1, D).
        
        B, D = feat_a.shape
        q = self.q_proj(feat_a).view(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(feat_b).view(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(feat_b).view(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention scores: (B, num_heads, 1, 1)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        
        # Weighted sum: (B, num_heads, 1, head_dim)
        attn_out = attn @ v
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B, D)
        
        # Residual + Norm
        x = self.norm1(feat_a + self.out_proj(attn_out))
        
        # FFN
        x = self.norm2(x + self.ffn(x))
        
        return x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttention_DualBackbone"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet-V2-S (Primary semantic extractor)
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # Backbone B: MobileNetV2 (Complementary, lightweight, different receptive field structure)
        # MobileNetV2 is ~2.3M params, EfficientNetV2S is ~21.5M. Total ~24M. Safe.
        self.backbone_b = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # Output dimensions:
        # EfficientNetV2S: 1280
        # MobileNetV2: 1280
        
        # Project to a shared, smaller dimension for efficient attention
        # 1280 -> 512
        self.dim = 512
        self.proj_a = nn.Linear(1280, self.dim)
        self.proj_b = nn.Linear(1280, self.dim)
        
        # Fusion: Cross-Attention (A attends to B)
        self.fusion = CrossAttentionFusion(self.dim, num_heads=8, dropout=dropout_prob)
        
        # Head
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
        
        # Extract global features
        feat_a = adaptive_pool_flatten(self.backbone_a(x))
        feat_b = adaptive_pool_flatten(self.backbone_b(x))
        
        # Project to common space
        feat_a = self.proj_a(feat_a)
        feat_b = self.proj_b(feat_b)
        
        # Fuse: A (Query) attends to B (Key/Value)
        fused = self.fusion(feat_a, feat_b)
        
        if is_probing:
            return fused
            
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones: lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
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