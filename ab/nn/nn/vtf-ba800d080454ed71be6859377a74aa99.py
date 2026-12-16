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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# New Architectural Components
# -------------------------------------------------

class CrossAttentionBlock(nn.Module):
    """
    Cross-attention block where Query comes from one feature set,
    and Key/Value come from another.
    """
    def __init__(self, dim, num_heads=4, dropout=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, q, kv):
        # q: (B, Nq, D), kv: (B, Nkv, D)
        B, Nq, D = q.shape
        Nkv = kv.shape[1]
        
        # Preserve original query for residual connection
        q_residual = q

        q = self.q_proj(q)
        k = self.k_proj(kv)
        v = self.v_proj(kv)

        q = q.view(B, Nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, Nkv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, Nkv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(B, Nq, D)
        out = self.out_proj(out)
        
        # Residual + Norm
        # Use q_residual (shape B, Nq, D) to match out (shape B, Nq, D)
        out = self.norm(q_residual + out)
        
        # FFN
        mlp_out = self.mlp(self.norm2(out))
        out = out + mlp_out
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "EfficientNetV2S_CrossAttention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone: EfficientNet V2 S
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # We will extract features from the backbone's final spatial output (B, 1280, H, W)
        # and also use a global pooled vector (B, 1280).
        
        # Project spatial features to a smaller dimension for attention
        self.spatial_proj = nn.Conv2d(1280, 256, kernel_size=1, bias=False)
        
        # Global projection
        self.global_proj = nn.Linear(1280, 256)
        
        # Cross Attention: Query is the global token, Key/Value are spatial tokens
        # This allows the global representation to attend to spatial details.
        self.cross_attn = CrossAttentionBlock(dim=256, num_heads=8, dropout=dropout_prob)
        
        # Final Classifier
        # Input: Global token (B, 256) + Mean of Spatial tokens (B, 256)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(512, out_shape[0])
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
        
        # 1. Backbone
        feat_map = self.backbone_a(x) # (B, 1280, H, W)
        
        # 2. Extract Global and Spatial
        B, C, H, W = feat_map.shape
        
        # Global: Adaptive Avg Pool -> (B, 1280)
        global_feat = torch.nn.functional.adaptive_avg_pool2d(feat_map, (1, 1)).flatten(1)
        global_feat = self.global_proj(global_feat) # (B, 256)
        
        # Spatial: 1x1 Conv -> (B, 256, H, W)
        spatial_feat = self.spatial_proj(feat_map)
        
        # Reshape Spatial to Sequence: (B, H*W, 256)
        spatial_seq = spatial_feat.flatten(2).transpose(1, 2)
        
        # 3. Cross Attention
        # Query: Global (B, 1, 256)
        # Key/Value: Spatial (B, H*W, 256)
        global_feat_seq = global_feat.unsqueeze(1)
        
        # The global token attends to all spatial tokens
        updated_global = self.cross_attn(global_feat_seq, spatial_seq) # (B, 1, 256)
        updated_global = updated_global.squeeze(1) # (B, 256)
        
        # Also take the mean of the spatial sequence as a summary
        spatial_mean = spatial_seq.mean(dim=1) # (B, 256)
        
        # 4. Fusion
        fused = torch.cat([updated_global, spatial_mean], dim=1) # (B, 512)
        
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