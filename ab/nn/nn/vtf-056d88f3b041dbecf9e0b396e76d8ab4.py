import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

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
# Spatial Cross-Attention Fusion
# -------------------------------------------------
class SpatialCrossAttention(nn.Module):
    """Cross-attention over spatial feature maps (H*W tokens) with gating."""
    def __init__(self, dim_a, dim_b, dim_out, heads=4):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads

        # Project both to common dim
        self.proj_a = nn.Linear(dim_a, dim_out)
        self.proj_b = nn.Linear(dim_b, dim_out)

        # Cross attention: A queries B's spatial tokens, B queries A's
        self.q_a = nn.Linear(dim_out, dim_out)
        self.k_b = nn.Linear(dim_out, dim_out)
        self.v_b = nn.Linear(dim_out, dim_out)

        self.q_b = nn.Linear(dim_out, dim_out)
        self.k_a = nn.Linear(dim_out, dim_out)
        self.v_a = nn.Linear(dim_out, dim_out)

        self.out_proj_a = nn.Linear(dim_out, dim_out)
        self.out_proj_b = nn.Linear(dim_out, dim_out)

        # FFN
        self.ffn_a = nn.Sequential(
            nn.Linear(dim_out, dim_out * 2),
            nn.GELU(),
            nn.Linear(dim_out * 2, dim_out)
        )
        self.ffn_b = nn.Sequential(
            nn.Linear(dim_out, dim_out * 2),
            nn.GELU(),
            nn.Linear(dim_out * 2, dim_out)
        )

        # Spatial gating: per-location gate
        self.spatial_gate = nn.Sequential(
            nn.Linear(dim_out * 2, dim_out),
            nn.GELU(),
            nn.Linear(dim_out, 1),
            nn.Sigmoid()
        )

        self.ln1_a = nn.LayerNorm(dim_out)
        self.ln2_a = nn.LayerNorm(dim_out)
        self.ln1_b = nn.LayerNorm(dim_out)
        self.ln2_b = nn.LayerNorm(dim_out)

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

    def _attention(self, q, k, v):
        B, L, D = q.shape
        H = self.heads
        hd = self.head_dim

        q = q.reshape(B, L, H, hd).permute(0, 2, 1, 3)
        k = k.reshape(B, L, H, hd).permute(0, 2, 1, 3)
        v = v.reshape(B, L, H, hd).permute(0, 2, 1, 3)

        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(B, L, D)
        return out

    def forward(self, feat_a, feat_b):
        """
        feat_a: (B, C_a, H, W)
        feat_b: (B, C_b, H, W)
        Returns: (B, dim_out, H, W) fused spatial features
        """
        B, Ca, H, W = feat_a.shape
        _, Cb, H2, W2 = feat_b.shape

        # Align spatial sizes
        if (H, W) != (H2, W2):
            feat_b = F.interpolate(feat_b, size=(H, W), mode='bilinear', align_corners=False)

        # Reshape to tokens: (B, HW, C)
        tokens_a = feat_a.flatten(2).transpose(1, 2)  # (B, HW, C_a)
        tokens_b = feat_b.flatten(2).transpose(1, 2)  # (B, HW, C_b)

        # Project to common dim
        a = self.proj_a(tokens_a)  # (B, HW, dim_out)
        b = self.proj_b(tokens_b)  # (B, HW, dim_out)

        # A attends to B (spatial cross-attention)
        qa = self.q_a(a)
        kb = self.k_b(b)
        vb = self.v_b(b)
        attn_1 = self._attention(qa, kb, vb)
        out_1 = self.out_proj_a(attn_1)
        a = self.ln1_a(a + out_1)
        a = a + self.ffn_a(a)
        a = self.ln2_a(a)

        # B attends to A
        qb = self.q_b(b)
        ka = self.k_a(a)
        va = self.v_a(a)
        attn_2 = self._attention(qb, ka, va)
        out_2 = self.out_proj_b(attn_2)
        b = self.ln1_b(b + out_2)
        b = b + self.ffn_b(b)
        b = self.ln2_b(b)

        # Spatial gated fusion
        gate = self.spatial_gate(torch.cat([a, b], dim=-1))  # (B, HW, 1)
        fused = gate * a + (1 - gate) * b  # (B, HW, dim_out)

        # Reshape back to spatial
        fused = fused.transpose(1, 2).reshape(B, self.dim_out, H, W)
        return fused


class MultiScalePooling(nn.Module):
    """Combine avg pool, max pool, and spatial attention pooling."""
    def __init__(self, dim):
        super().__init__()
        self.attention_pool = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        """x: (B, C, H, W) -> (B, C*3)"""
        B, C, H, W = x.shape
        avg = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        maxp = F.adaptive_max_pool2d(x, (1, 1)).flatten(1)

        # Attention pooling
        tokens = x.flatten(2).transpose(1, 2)  # (B, HW, C)
        attn_weights = self.attention_pool(tokens)  # (B, HW, 1)
        attn_pool = (tokens * attn_weights).sum(dim=1)  # (B, C)

        return torch.cat([avg, maxp, attn_pool], dim=1)


# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SpatialCrossAttentionMultiScale"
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
            feat_a = self.backbone_a(dummy)  # (1, C_a, H, W)
            feat_b = self.backbone_b(dummy)  # (1, C_b, H2, W2)

            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]

        # Target dimension for fusion
        dim_out = 256

        # Spatial cross-attention
        self.fusion = SpatialCrossAttention(dim_a, dim_b, dim_out, heads=4).to(self.device)

        # Multi-scale pooling on fused spatial features
        self.multi_scale_pool = MultiScalePooling(dim_out).to(self.device)

        # Final classifier
        self.classifier = nn.Linear(dim_out * 3, num_classes).to(self.device)

        # Initialize classifier
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)

        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        feat_a = self.backbone_a(x)  # (B, C_a, H, W)
        feat_b = self.backbone_b(x)  # (B, C_b, H2, W2)

        # Spatial cross-attention fusion
        fused_spatial = self.fusion(feat_a, feat_b)  # (B, dim_out, H, W)

        # Multi-scale pooling
        fused_vec = self.multi_scale_pool(fused_spatial)  # (B, dim_out*3)

        if is_probing:
            return fused_vec
        return self.classifier(fused_vec)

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