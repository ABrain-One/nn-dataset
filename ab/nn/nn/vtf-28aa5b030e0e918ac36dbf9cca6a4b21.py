import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

# -------------------------------------------------
# Wrapper & Helpers (FIXED)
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
# AMP / Hyperparams (FIXED)
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Spatial Cross-Attention Fusion
# -------------------------------------------------
class SpatialCrossAttention(nn.Module):
    """Bidirectional cross-attention over spatial tokens from two backbones."""
    def __init__(self, dim, heads=4, ffn_mult=2):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        # Bidirectional QKV projections
        # Forward: A queries, B keys/values
        self.q_a = nn.Linear(dim, dim)
        self.k_b = nn.Linear(dim, dim)
        self.v_b = nn.Linear(dim, dim)
        # Reverse: B queries, A keys/values
        self.q_b = nn.Linear(dim, dim)
        self.k_a = nn.Linear(dim, dim)
        self.v_a = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim, dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Linear(dim * ffn_mult, dim),
        )

        # Gating for fusion
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

        # Layer norms
        self.ln_q_a = nn.LayerNorm(dim)
        self.ln_kv_b = nn.LayerNorm(dim)
        self.ln_q_b = nn.LayerNorm(dim)
        self.ln_kv_a = nn.LayerNorm(dim)
        self.ln_out = nn.LayerNorm(dim)
        self.ln_ffn = nn.LayerNorm(dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _attn(self, q, k, v):
        """Multi-head attention. q,k,v: (B, N, D)"""
        B, N, D = q.shape
        H = self.heads
        hd = self.head_dim

        q = q.reshape(B, N, H, hd).permute(0, 2, 1, 3)
        k = k.reshape(B, N, H, hd).permute(0, 2, 1, 3)
        v = v.reshape(B, N, H, hd).permute(0, 2, 1, 3)

        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(B, N, D)
        return out

    def forward(self, feat_a, feat_b):
        """
        feat_a: (B, C_a, H_a, W_a)
        feat_b: (B, C_b, H_b, W_b)
        Both are already projected to `dim` channels externally.
        """
        # Flatten spatial dims to get tokens
        B, C, H_a, W_a = feat_a.shape
        B, C, H_b, W_b = feat_b.shape

        # Reshape to (B, N, D)
        a = feat_a.flatten(2).transpose(1, 2)  # (B, H_a*W_a, D)
        b = feat_b.flatten(2).transpose(1, 2)  # (B, H_b*W_b, D)

        # Forward cross-attention: A queries, B keys/values
        qa = self.ln_q_a(self.q_a(a))
        kb = self.ln_kv_b(self.k_b(b))
        vb = self.ln_kv_b(self.v_b(b))
        attn_out_a = self._attn(qa, kb, vb)
        out_a = self.out_proj(attn_out_a)

        # Reverse cross-attention: B queries, A keys/values
        qb = self.ln_q_b(self.q_b(b))
        ka = self.ln_kv_a(self.k_a(a))
        va = self.ln_kv_a(self.v_a(a))
        attn_out_b = self._attn(qb, ka, va)
        out_b = self.out_proj(attn_out_b)

        # Residual + LN
        a = self.ln_out(a + out_a)
        b = self.ln_out(b + out_b)

        # FFN
        a = self.ln_ffn(a + self.ffn(a))
        b = self.ln_ffn(b + self.ffn(b))

        # Gated fusion: per-token gate
        # Use mean-pooled versions for gate to keep it lightweight
        a_pool = a.mean(dim=1, keepdim=True)  # (B, 1, D)
        b_pool = b.mean(dim=1, keepdim=True)  # (B, 1, D)
        gate = self.gate(torch.cat([a_pool, b_pool], dim=2))  # (B, 1, D)

        # Apply gate: fused = gate * a + (1-gate) * b
        fused = gate * a + (1 - gate) * b

        # Global average pool to get final vector
        fused_vec = fused.mean(dim=1)  # (B, D)

        return fused_vec

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SpatialCrossAttention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones with truncate=2 to get spatial feature maps
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()

        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)

        with torch.no_grad():
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)

            ch_a = feat_a.shape[1]
            ch_b = feat_b.shape[1]

            # Target dimension for shared space
            dim = 256

        # 1x1 conv projections to shared dimension
        self.proj_a = nn.Conv2d(ch_a, dim, kernel_size=1, bias=False).to(self.device)
        self.proj_b = nn.Conv2d(ch_b, dim, kernel_size=1, bias=False).to(self.device)

        # Spatial cross-attention fusion
        self.fusion = SpatialCrossAttention(dim, heads=4, ffn_mult=2).to(self.device)

        # Classifier
        self.classifier = nn.Linear(dim, num_classes).to(self.device)
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)

        # Initialize projections
        nn.init.kaiming_uniform_(self.proj_a.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.proj_b.weight, a=np.sqrt(5))

        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)

        # Project to shared dimension
        feat_a = self.proj_a(feat_a)
        feat_b = self.proj_b(feat_b)

        # Spatial cross-attention fusion
        fused = self.fusion(feat_a, feat_b)

        if is_probing:
            return fused
        return self.classifier(fused)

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