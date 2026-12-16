import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers (Fixed)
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
# Lightweight Cross-Attention Fusion
# -------------------------------------------------
class LightweightCrossAttention(nn.Module):
    """
    Efficient cross-attention using a single attention head and low-rank projections.
    Designed to be lightweight and fast to converge.
    """
    def __init__(self, dim_a, dim_b, dim_hidden=256, dropout=0.1):
        super().__init__()
        # Project to a smaller hidden dimension for efficiency
        self.proj_q = nn.Linear(dim_a, dim_hidden)
        self.proj_k = nn.Linear(dim_b, dim_hidden)
        self.proj_v = nn.Linear(dim_b, dim_hidden)
        
        self.norm_q = nn.LayerNorm(dim_hidden)
        self.norm_kv = nn.LayerNorm(dim_hidden)
        
        # Single head attention (no multi-head to save params)
        self.scale = dim_hidden ** -0.5
        
        # Output projection back to dim_a
        self.proj_out = nn.Linear(dim_hidden, dim_a)
        
        self.gate = nn.Sequential(
            nn.Linear(dim_a, dim_a // 8),
            nn.GELU(),
            nn.Linear(dim_a // 8, dim_a),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(dropout)
        self.norm_final = nn.LayerNorm(dim_a)

    def forward(self, feat_a, feat_b):
        # feat_a: (B, dim_a) - Query source (B3)
        # feat_b: (B, dim_b) - Key/Value source (B1)
        
        # Project to hidden dim
        q = self.norm_q(self.proj_q(feat_a)) # (B, hidden)
        k = self.norm_kv(self.proj_k(feat_b)) # (B, hidden)
        v = self.norm_kv(self.proj_v(feat_b)) # (B, hidden)
        
        # Compute attention score
        # (B, hidden) x (B, hidden) -> (B, 1)
        attn_score = torch.bmm(q.unsqueeze(1), k.unsqueeze(2)) * self.scale
        attn_weight = torch.softmax(attn_score, dim=-1) # (B, 1, 1)
        
        # Weighted value
        attn_out = torch.bmm(attn_weight, v.unsqueeze(1)).squeeze(1) # (B, hidden)
        
        # Project back to dim_a
        attn_out = self.proj_out(attn_out)
        
        # Gated fusion
        gate = self.gate(feat_a)
        fused = gate * attn_out + (1 - gate) * feat_a
        
        fused = self.norm_final(self.dropout(fused))
        
        return fused

# -------------------------------------------------
# Net (Redesigned Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet-B3: truncate=2 to keep spatial features (B, 1536, 7, 7)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        
        # EfficientNet-B1: truncate=2 to keep spatial features (B, 1280, 7, 7)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        # --- Feature Processing ---
        dim_a = 1536  # B3 output channels
        dim_b = 1280  # B1 output channels
        
        # Project B1 global features to match B3 dimension
        self.proj_b_global = nn.Linear(dim_b, dim_a)
        
        # Lightweight Cross-Attention Fusion
        self.fusion = LightweightCrossAttention(dim_a, dim_a, dim_hidden=256, dropout=dropout_prob)
        
        # Final Classifier Input Dimension
        # Concatenate fused feature (dim_a) with original B3 global feature (dim_a)
        final_dim = dim_a * 2
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0], final_dim)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, final_dim):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            # We know the dimension is fixed by design
            pass
        self.classifier = nn.Linear(final_dim, num_classes)
        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Extract spatial features
        feat_a = self.backbone_a(x) # (B, 1536, 7, 7)
        feat_b = self.backbone_b(x) # (B, 1280, 7, 7)
        
        # 2. Global Pooling
        g_a = adaptive_pool_flatten(feat_a) # (B, 1536)
        g_b = adaptive_pool_flatten(feat_b) # (B, 1280)
        
        # 3. Project B1 global features to match B3
        g_b_proj = self.proj_b_global(g_b) # (B, 1536)
        
        # 4. Cross-Attention Fusion
        # Query: g_a, Key/Value: g_b_proj
        fused = self.fusion(g_a, g_b_proj) # (B, 1536)
        
        # 5. Combine
        # Concatenate fused with original g_a
        final_feat = torch.cat([fused, g_a], dim=1) # (B, 3072)
        
        if is_probing: return final_feat
        return self.classifier(final_feat)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
        )
        self._scaler = make_scaler(enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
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
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()