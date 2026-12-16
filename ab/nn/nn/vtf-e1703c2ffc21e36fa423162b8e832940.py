import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import math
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
# Net (Spatial Cross-Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Spatial_CrossAttention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # Backbones
        # EfficientNet-B3: Top-1 82.0%
        # EfficientNet-B1: Top-1 79.8%
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # Feature Dimensions
        dim_a = 1536  # EfficientNet-B3 final feature dim
        dim_b = 1280  # EfficientNet-B1 final feature dim
        
        # Spatial dimensions at the final layer (14x14 for 224x224 input)
        # We will use these spatial features for cross-attention.
        # Note: The backbones output (B, C, 14, 14) when truncated with truncate=1?
        # Actually, TorchVision wrapper with truncate=1 removes the classifier.
        # EfficientNet features output (B, C, H, W).
        # For 224x224 input, EfficientNet-B3/B1 final feature map is 14x14.
        
        # We project these to a common embedding dimension for attention.
        embed_dim = 256
        
        # Projectors for spatial features
        self.proj_a_spatial = nn.Conv2d(dim_a, embed_dim, kernel_size=1)
        self.proj_b_spatial = nn.Conv2d(dim_b, embed_dim, kernel_size=1)
        
        # Cross-Attention Module
        # We treat B features as Queries and A features as Keys/Values.
        # This allows B to "look at" A's spatial map.
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True, dropout=dropout_prob)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Fusion Head
        # After attention, we have refined spatial features from B (guided by A).
        # We also have global features from both.
        
        # Global projections
        self.proj_a_global = nn.Linear(dim_a, embed_dim)
        self.proj_b_global = nn.Linear(dim_b, embed_dim)
        
        # Final classifier takes: 
        # 1. Global A (embed_dim)
        # 2. Global B (embed_dim)
        # 3. Pooled Refined B (embed_dim)
        # 4. Pooled Refined A (embed_dim) -- optional, but let's keep it symmetric-ish or just use refined B
        # Let's use: Global A, Global B, Pooled Refined B, Pooled Refined A (symmetric cross-attn? No, just B attending to A is enough to capture interaction)
        
        # To be safe and robust, let's do bidirectional cross-attention or just simple concatenation of pooled attention outputs.
        # Let's stick to: B attends to A.
        # Output features:
        # - Global A
        # - Global B
        # - Pooled Refined B (output of cross attn)
        # - Pooled Refined A (output of cross attn? No, cross attn only refines Q)
        # Let's add a reverse attention too? A attends to B.
        
        self.cross_attn_rev = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True, dropout=dropout_prob)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Final input dim: embed_dim * 4
        final_dim = embed_dim * 4
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(final_dim, out_shape[0])
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get features
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Ensure 4D
        if feat_a.dim() == 2: feat_a = feat_a.unsqueeze(-1).unsqueeze(-1)
        if feat_b.dim() == 2: feat_b = feat_b.unsqueeze(-1).unsqueeze(-1)
        
        # Global features
        glob_a = adaptive_pool_flatten(feat_a)
        glob_b = adaptive_pool_flatten(feat_b)
        
        # Spatial features for attention
        # Resize to a common small grid if needed, but 14x14 is fine.
        # Project to embed_dim
        sa = self.proj_a_spatial(feat_a) # (B, 256, 14, 14)
        sb = self.proj_b_spatial(feat_b) # (B, 256, 14, 14)
        
        # Flatten spatial dims for attention: (B, H*W, C)
        B, C, H, W = sa.shape
        sa_flat = sa.flatten(2).transpose(1, 2) # (B, 196, 256)
        sb_flat = sb.flatten(2).transpose(1, 2) # (B, 196, 256)
        
        # Cross Attention 1: B queries A
        # Q: sb_flat, K: sa_flat, V: sa_flat
        attn_out_b, _ = self.cross_attn(query=self.norm1(sb_flat), key=sa_flat, value=sa_flat)
        # Residual
        refined_b = sb_flat + attn_out_b
        
        # Cross Attention 2: A queries B
        # Q: sa_flat, K: sb_flat, V: sb_flat
        attn_out_a, _ = self.cross_attn_rev(query=self.norm2(sa_flat), key=sb_flat, value=sb_flat)
        # Residual
        refined_a = sa_flat + attn_out_a
        
        # Pool refined spatial features
        pooled_refined_b = refined_b.mean(dim=1) # (B, 256)
        pooled_refined_a = refined_a.mean(dim=1) # (B, 256)
        
        # Project global features
        glob_a_proj = self.proj_a_global(glob_a)
        glob_b_proj = self.proj_b_global(glob_b)
        
        # Fuse
        fused = torch.cat([glob_a_proj, glob_b_proj, pooled_refined_b, pooled_refined_a], dim=1)
        
        if is_probing:
            return fused
            
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A and B): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        # P13 base: every pretrained backbone (attributes whose names start with "backbone") at 1x; every other
        # parameter (necks, fusion, heads, classifier) at 5x. For P4 B (record + recipe) this gives exactly its two groups.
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
