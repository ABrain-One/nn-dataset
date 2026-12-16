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
# Multi-Scale Spatial Cross-Attention Fusion
# -------------------------------------------------
class MultiScaleFusion(nn.Module):
    """
    Fuses two spatial feature maps using:
    1. 1x1 projection to common dim
    2. Bidirectional cross-attention (spatial)
    3. Gated combination
    4. Multi-scale pooling (global avg + max + spatial mean of attention)
    5. Concatenation of global and spatially-pooled features
    """
    def __init__(self, dim_a, dim_b, dim_out=256, heads=8):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads

        # Project to common dimension
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)

        # Cross-attention: A queries B
        self.q_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)

        # Cross-attention: B queries A
        self.q_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)

        # Output projections
        self.out_proj_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.out_proj_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)

        # Gating: learn per-spatial-location blend
        self.gate = nn.Conv2d(dim_out * 2, dim_out, kernel_size=1, bias=False)

        # LayerNorm for stability
        self.ln_a = nn.LayerNorm(dim_out)
        self.ln_b = nn.LayerNorm(dim_out)

        # Multi-scale pooling: combine GAP, GMP, and learned spatial pooling
        self.spatial_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.spatial_max = nn.AdaptiveMaxPool2d((1, 1))

        # Final projection to classifier input
        self.feat_proj = nn.Linear(dim_out * 3, dim_out)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Initialize output projections to near-zero so residuals start small
        nn.init.zeros_(self.out_proj_a.weight)
        nn.init.zeros_(self.out_proj_b.weight)

        # Initialize gate bias to 0 → sigmoid(0)=0.5 balanced start
        if self.gate.bias is not None:
            nn.init.zeros_(self.gate.bias)

    def _attention(self, q, k, v):
        B, C, H, W = q.shape
        Hh = self.heads
        hd = self.head_dim

        q = q.reshape(B, Hh, hd, H, W).permute(0, 1, 3, 2, 4).reshape(B, Hh, H*W, hd)
        k = k.reshape(B, Hh, hd, H, W).permute(0, 1, 3, 2, 4).reshape(B, Hh, H*W, hd)
        v = v.reshape(B, Hh, hd, H, W).permute(0, 1, 3, 2, 4).reshape(B, Hh, H*W, hd)

        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)

        out = attn @ v
        out = out.reshape(B, Hh, H, W, hd).permute(0, 1, 4, 2, 3).reshape(B, C, H, W)
        return out

    def forward(self, feat_a, feat_b):
        # Project
        a = self.proj_a(feat_a)
        b = self.proj_b(feat_b)

        # Cross-attention with residual
        attn_a = self._attention(self.q_a(a), self.k_b(b), self.v_b(b))
        attn_b = self._attention(self.q_b(b), self.k_a(a), self.v_a(a))

        a = a + self.out_proj_a(attn_a)
        b = b + self.out_proj_b(attn_b)

        # LayerNorm (channel-wise)
        a_ln = self.ln_a(a.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        b_ln = self.ln_b(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        # Gated spatial fusion
        cat_ab = torch.cat([a_ln, b_ln], dim=1)
        gate = torch.sigmoid(self.gate(cat_ab))
        fused = gate * a_ln + (1.0 - gate) * b_ln

        # Multi-scale pooling
        gap = self.spatial_pool(fused).flatten(1)
        gmp = self.spatial_max(fused).flatten(1)
        # Learned spatial mean (just avg pool again but from fused)
        spatial_mean = fused.mean(dim=[2, 3])

        # Combine all three pooling statistics
        combined = torch.cat([gap, gmp, spatial_mean], dim=1)
        fused_vec = self.feat_proj(combined)

        return fused_vec

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScaleCrossAttn"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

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

            if feat_a.shape[2:] != feat_b.shape[2:]:
                if feat_a.shape[2] < feat_b.shape[2]:
                    feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
                else:
                    feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)

            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]

        self.fusion = MultiScaleFusion(dim_a, dim_b, dim_out=256, heads=8).to(self.device)
        self.classifier = nn.Linear(256, num_classes).to(self.device)

        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)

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

        if feat_a.shape[2:] != feat_b.shape[2:]:
            if feat_a.shape[2] < feat_b.shape[2]:
                feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
            else:
                feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)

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