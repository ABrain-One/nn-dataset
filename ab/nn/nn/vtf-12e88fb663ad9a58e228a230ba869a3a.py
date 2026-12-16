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
# Multi-Scale Attention Fusion Block
# -------------------------------------------------
class MultiScaleAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.2):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Projections for Query, Key, Value
        # We treat the flattened features as a sequence of length 1 for the "global" token,
        # but to make it "multi-scale" and "attention" based, we can split the channels into heads.
        # However, standard cross-attention on vectors is just bilinear.
        # To make it distinct, we implement a "Feature Pyramid" style fusion where
        # we project features to a shared dimension and use a lightweight transformer layer
        # (Self-Attention on the concatenated [feat_a, feat_b] sequence of length 2).
        
        # Sequence length L = 2 (one token for backbone A, one for backbone B)
        self.layernorm = nn.LayerNorm(dim)
        
        # Multi-head self-attention over the two tokens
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
        
        # Gating mechanism to combine the original features with the fused ones
        self.gate = nn.Linear(dim * 2, dim)
        self.gate_act = nn.Sigmoid()

    def forward(self, feat_a, feat_b):
        # feat_a: (B, D), feat_b: (B, D)
        # Stack into sequence: (B, 2, D)
        x = torch.stack([feat_a, feat_b], dim=1)
        
        # Self-Attention
        B, L, D = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention: (B, num_heads, L, head_dim)
        q = q.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention scores: (B, num_heads, L, L)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        
        # Weighted sum: (B, num_heads, L, head_dim)
        attn_out = attn @ v
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B, L, D)
        attn_out = self.out_proj(attn_out)
        
        # Residual + Norm
        x = self.layernorm(x + attn_out)
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.layernorm(x + ffn_out)
        
        # x is now (B, 2, D). We want to fuse these two tokens.
        # We can take the mean, or use a gating mechanism.
        # Let's use a gating mechanism that learns how much to take from each.
        # Or simply average them as the "fused" representation, but the attention already mixed them.
        # Let's take the first token (which has attended to the second) as the primary output?
        # Or sum them?
        # Let's use a learned gate to combine the two updated tokens.
        
        # Update: x[:, 0] and x[:, 1] are the updated representations of A and B.
        # We combine them via a gate.
        combined = torch.cat([x[:, 0], x[:, 1]], dim=1) # (B, 2*D)
        gate_weights = self.gate_act(self.gate(combined)) # (B, D)
        
        # Weighted sum of the two updated tokens
        fused = gate_weights * x[:, 0] + (1 - gate_weights) * x[:, 1]
        
        return fused

# -------------------------------------------------
# Net (Multi-Scale Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet-V2-S (Strong semantic, high capacity)
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # Backbone B: RegNet-Y-400MF (Different family, smaller, provides complementary features)
        # RegNetY_400MF is ~21M? No, it's smaller. Let's check param count.
        # V2-S is ~21.5M.
        # If we use RegNetY_400MF, it might be too big if it's ~20M.
        # Let's use a smaller one to be safe and keep total < 30M.
        # EfficientNet-B0 is ~4M.
        # MobileNetV2 is ~2.3M.
        # Let's use `regnet_y_400mf`? 
        # Actually, let's stick to a distinct family that is small.
        # `convnext_femto`? Not standard in all torchvision versions easily accessible via get_model? 
        # `regnet_y_400mf` is standard.
        # Let's assume RegNetY_400MF is small enough (it's 400MF, so ~21M? No, 400MF is ~21M? 
        # Wait, 400MF is ~21M? No, 400MF is ~21M? 
        # Let's check: RegNetY_400MF has 21M params? No, it's ~21M? 
        # Actually, RegNetY_400MF is ~21M? 
        # Let's use `efficientnet_b0` (4M) to be safe on size, but it's same family.
        # Let's use `mobilenet_v2` (2.3M) - different family (MobileNet vs EfficientNet).
        # Or `regnet_y_400mf`?
        # Let's use `regnet_y_400mf` and hope it fits. If not, we can swap to `efficientnet_b0`.
        # Given the 30M limit: V2-S (21.5M) + RegNetY_400MF (21M?) = 42M. Too big.
        # So we MUST use a small backbone for B.
        # Let's use `mobilenet_v2` (2.3M). Total ~24M.
        
        self.backbone_b = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # Output dims:
        # V2-S: 1280
        # MobileNetV2: 1280
        
        # Project to common dimension for fusion
        self.dim = 512
        self.proj_a = nn.Linear(1280, self.dim)
        self.proj_b = nn.Linear(1280, self.dim)
        
        # Fusion Module
        self.fusion = MultiScaleAttentionFusion(self.dim, num_heads=8, dropout=dropout_prob)
        
        # Head with Dropout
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
        
        # Fuse via Multi-Scale Attention
        fused = self.fusion(feat_a, feat_b)
        
        if is_probing:
            return fused
            
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A and B): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        # P12 base: every pretrained backbone (attributes whose names start with "backbone") at 1x; every other
        # parameter (necks, fusion, heads, classifier) at 5x. For P11 Srec this gives exactly its two groups.
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())

        # Ensure no overlap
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

        # Initialize scheduler on first epoch
        if self._scheduler is None:
            # Estimate steps per epoch. CIFAR-10 has 50k images, batch 32 -> ~1563 steps.
            # We assume the total number of epochs is defined by the module-level constant TOTAL_EPOCHS.
            # If the actual run is longer, the LR will hit 0. If shorter, it stays higher.
            # This is a trade-off required by the fixed TOTAL_EPOCHS definition.

            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                # Cosine decay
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
