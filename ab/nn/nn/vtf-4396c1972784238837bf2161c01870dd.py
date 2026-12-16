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
# Multi-scale feature extractor from EfficientNet
# -------------------------------------------------
class EfficientNetMultiScale(nn.Module):
    """
    Extracts features from multiple stages of an EfficientNet backbone.
    Uses truncate to get spatial features from the final stage,
    and also taps an intermediate stage.
    """
    def __init__(self, backbone_name, in_channels=3, device=None):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = TorchVision(backbone_name, in_channels=in_channels, truncate=2)
        # We'll also grab an intermediate feature by re-running part of the network
        # For simplicity, we use the final spatial output and a downsampled version
        self.backbone.to(device) if device else None

    def forward(self, x):
        # Final spatial features
        feat_final = self.backbone(x)  # (B, C, H, W)
        # Create a multi-scale representation by pooling at different spatial resolutions
        # feat_final is already spatial; we'll create tokens at 1x1, 2x2, 4x4
        B, C, H, W = feat_final.shape
        # Pool to get tokens at different scales
        token_1x1 = F.adaptive_avg_pool2d(feat_final, (1, 1))  # (B, C, 1, 1)
        token_2x2 = F.adaptive_avg_pool2d(feat_final, (2, 2))   # (B, C, 2, 2)
        token_4x4 = F.adaptive_avg_pool2d(feat_final, (4, 4))   # (B, C, 4, 4)
        return feat_final, token_1x1, token_2x2, token_4x4

# -------------------------------------------------
# Lightweight Cross-Attention over Spatial Tokens
# -------------------------------------------------
class SpatialCrossAttention(nn.Module):
    """
    Cross-attention between spatial tokens from two backbones.
    Each backbone provides tokens at multiple scales.
    """
    def __init__(self, dim, num_tokens=16, heads=4):
        super().__init__()
        self.dim = dim
        self.num_tokens = num_tokens
        self.heads = heads
        self.head_dim = dim // heads

        # Project each backbone's features to common dim
        self.proj_a = nn.Linear(dim, dim)
        self.proj_b = nn.Linear(dim, dim)

        # Cross attention: A attends to B
        self.q_a = nn.Linear(dim, dim)
        self.k_b = nn.Linear(dim, dim)
        self.v_b = nn.Linear(dim, dim)

        # Reverse: B attends to A
        self.q_b = nn.Linear(dim, dim)
        self.k_a = nn.Linear(dim, dim)
        self.v_a = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim, dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )

        # Gating for fusion
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ln3 = nn.LayerNorm(dim)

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

    def forward(self, tokens_a, tokens_b):
        """
        tokens_a, tokens_b: (B, L, D) - spatial tokens from each backbone
        """
        # Project to common dimension
        a = self.proj_a(tokens_a)  # (B, L, D)
        b = self.proj_b(tokens_b)  # (B, L, D)

        # A attends to B
        qa = self.q_a(a)
        kb = self.k_b(b)
        vb = self.v_b(b)
        attn_1 = self._attention(qa, kb, vb)

        # B attends to A
        qb = self.q_b(b)
        ka = self.k_a(a)
        va = self.v_a(a)
        attn_2 = self._attention(qb, ka, va)

        # Project back + residual + LN
        out_1 = self.out_proj(attn_1)
        out_2 = self.out_proj(attn_2)

        a = self.ln1(a + out_1)
        b = self.ln2(b + out_2)

        # FFN
        a = self.ln3(a + self.ffn(a))
        b = self.ln3(b + self.ffn(b))

        # Gated fusion: combine the two attended representations
        gate = self.gate(torch.cat([a, b], dim=-1))  # (B, L, D)
        fused = gate * a + (1 - gate) * b  # (B, L, D)

        # Global average pool over tokens to get final vector
        fused_vec = fused.mean(dim=1)  # (B, D)

        return fused_vec

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScaleSpatialCrossAttention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones with truncate=2 to get spatial features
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

            ch_a = feat_a.shape[1]  # channels of B3 final stage
            ch_b = feat_b.shape[1]  # channels of B1 final stage

            # We'll project both to a common dimension
            dim_out = 256

            # Create spatial tokens: pool to 4x4 = 16 tokens
            # feat_a: (1, ch_a, H_a, W_a)
            # feat_b: (1, ch_b, H_b, W_b)
            # We'll create tokens at 4x4 resolution
            tokens_a = F.adaptive_avg_pool2d(feat_a, (4, 4)).flatten(2)  # (1, ch_a, 16)
            tokens_b = F.adaptive_avg_pool2d(feat_b, (4, 4)).flatten(2)  # (1, ch_b, 16)

            # Project to common dim
            self.proj_a = nn.Linear(ch_a, dim_out).to(self.device)
            self.proj_b = nn.Linear(ch_b, dim_out).to(self.device)

            tokens_a_proj = self.proj_a(tokens_a.transpose(1, 2))  # (1, 16, dim_out)
            tokens_b_proj = self.proj_b(tokens_b.transpose(1, 2))  # (1, 16, dim_out)

        # Cross-attention module
        self.fusion = SpatialCrossAttention(dim_out, num_tokens=16, heads=4).to(self.device)
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)

        # Initialize classifier
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)

        # Initialize projections
        nn.init.kaiming_uniform_(self.proj_a.weight, a=np.sqrt(5))
        nn.init.zeros_(self.proj_a.bias)
        nn.init.kaiming_uniform_(self.proj_b.weight, a=np.sqrt(5))
        nn.init.zeros_(self.proj_b.bias)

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

        feat_a = self.backbone_a(x)  # (B, ch_a, H_a, W_a)
        feat_b = self.backbone_b(x)  # (B, ch_b, H_b, W_b)

        # Create spatial tokens at 4x4 resolution
        tokens_a = F.adaptive_avg_pool2d(feat_a, (4, 4)).flatten(2)  # (B, ch_a, 16)
        tokens_b = F.adaptive_avg_pool2d(feat_b, (4, 4)).flatten(2)  # (B, ch_b, 16)

        # Project to common dimension
        tokens_a_proj = self.proj_a(tokens_a.transpose(1, 2))  # (B, 16, dim_out)
        tokens_b_proj = self.proj_b(tokens_b.transpose(1, 2))  # (B, 16, dim_out)

        fused = self.fusion(tokens_a_proj, tokens_b_proj)  # (B, dim_out)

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