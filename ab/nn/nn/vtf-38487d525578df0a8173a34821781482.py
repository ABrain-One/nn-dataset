import torch
import torch.nn as nn
import numpy as np
import gc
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
# Cross-Attention Fusion Module
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    """Bidirectional cross-attention with learned gating and LayerNorm."""
    def __init__(self, dim_a, dim_b, shared_dim=256, n_heads=4, spatial=7):
        super().__init__()
        self.spatial = spatial
        self.shared_dim = shared_dim
        self.n_heads = n_heads
        self.head_dim = shared_dim // n_heads

        # Project each backbone's features to shared dim
        self.proj_a = nn.Linear(dim_a, shared_dim)
        self.proj_b = nn.Linear(dim_b, shared_dim)

        # Cross-attention: A attends to B, and B attends to A
        # Each uses multi-head attention
        self.cross_attn_ab = nn.MultiheadAttention(embed_dim=shared_dim, num_heads=n_heads, batch_first=True)
        self.cross_attn_ba = nn.MultiheadAttention(embed_dim=shared_dim, num_heads=n_heads, batch_first=True)

        # Learned gates (start near 0 so initial output ≈ simple concat)
        self.gate_ab = nn.Parameter(torch.zeros(1))
        self.gate_ba = nn.Parameter(torch.zeros(1))

        # LayerNorm for stability
        self.ln_a = nn.LayerNorm(shared_dim)
        self.ln_b = nn.LayerNorm(shared_dim)

        # Final fusion: concat the two gated streams → project to output
        self.fuse = nn.Sequential(
            nn.Linear(shared_dim * 2, shared_dim),
            nn.GELU(),
            nn.Linear(shared_dim, shared_dim),
        )

    def forward(self, feat_a, feat_b):
        """
        feat_a: (B, C_a, H_a, W_a)
        feat_b: (B, C_b, H_b, W_b)
        Returns: (B, shared_dim) fused vector
        """
        # Resize to common spatial size
        sa = self.spatial
        feat_a = torch.nn.functional.adaptive_avg_pool2d(feat_a, (sa, sa))  # (B, C_a, sa, sa)
        feat_b = torch.nn.functional.adaptive_avg_pool2d(feat_b, (sa, sa))  # (B, C_b, sa, sa)

        B, Ca, H, W = feat_a.shape
        B2, Cb, H2, W2 = feat_b.shape

        # Flatten spatial: (B, H*W, C)
        x_a = feat_a.flatten(2).transpose(1, 2)  # (B, sa*sa, C_a)
        x_b = feat_b.flatten(2).transpose(1, 2)  # (B, sa*sa, C_b)

        # Project to shared dim
        x_a = self.proj_a(x_a)  # (B, sa*sa, shared_dim)
        x_b = self.proj_b(x_b)  # (B, sa*sa, shared_dim)

        # Cross-attention: A queries, B keys/values
        attn_out_ab, _ = self.cross_attn_ab(query=x_a, key=x_b, value=x_b)
        # Cross-attention: B queries, A keys/values
        attn_out_ba, _ = self.cross_attn_ba(query=x_b, key=x_a, value=x_a)

        # Gated residual: start with identity, add gated attention
        fused_a = self.ln_a(x_a + torch.sigmoid(self.gate_ab) * attn_out_ab)
        fused_b = self.ln_b(x_b + torch.sigmoid(self.gate_ba) * attn_out_ba)

        # Global average pool over spatial
        fused_a = fused_a.mean(dim=1)  # (B, shared_dim)
        fused_b = fused_b.mean(dim=1)  # (B, shared_dim)

        # Concatenate and project
        fused = torch.cat([fused_a, fused_b], dim=1)  # (B, 2*shared_dim)
        fused = self.fuse(fused)  # (B, shared_dim)

        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttentionFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones with truncate=1 to get spatial feature maps
        # B3 outputs 1536 channels, B1 outputs 1280 channels
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

        # Cross-attention fusion
        dim_a = 1536
        dim_b = 1280
        self.fusion = CrossAttentionFusion(
            dim_a=dim_a,
            dim_b=dim_b,
            shared_dim=256,
            n_heads=4,
            spatial=7
        ).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        # Get spatial feature maps from both backbones
        feat_a = self.backbone_a(x)  # (B, 1536, H_a, W_a)
        feat_b = self.backbone_b(x)  # (B, 1280, H_b, W_b)

        # Cross-attention fusion
        fused = self.fusion(feat_a, feat_b)  # (B, 256)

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