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
# Fusion Module: Gated Spatial-Global Fusion
# -------------------------------------------------
class GatedSpatialGlobalFusion(nn.Module):
    """
    Fuses two spatial feature maps using:
    1. 1x1 conv projections to common dim
    2. Global average pooling of each
    3. Spatial cross-attention (lightweight, single head)
    4. Gated combination of spatial and global info
    5. Final pooling
    """
    def __init__(self, dim_a, dim_b, dim_out=256):
        super().__init__()
        self.dim_out = dim_out
        
        # Project to common dimension
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Lightweight cross-attention: single head, operate on spatial tokens
        # For 8x8 = 64 tokens, this is very cheap
        self.q_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # Output projection
        self.out_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # Gating: combines spatial attention output with global pooled features
        # Gate input: [global_a, global_b, spatial_out] -> dim_out
        self.gate = nn.Sequential(
            nn.Linear(dim_out * 3, dim_out, bias=False),
            nn.Sigmoid()
        )
        
        # LayerNorm for stability
        self.ln = nn.LayerNorm(dim_out)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        # Initialize gate to start near 0.5 (balanced)
        # Sigmoid(0) = 0.5, so zero-init the gate's linear layer bias
        if hasattr(self.gate, '0'):
            if self.gate[0].bias is not None:
                nn.init.zeros_(self.gate[0].bias)
            # Small weight init so gate starts near 0.5
            nn.init.constant_(self.gate[0].weight, 0.01)

    def _cross_attention(self, q, k, v):
        """Cross-attention: q from one, k/v from other. All (B, C, H, W)."""
        B, C, H, W = q.shape
        q = q.reshape(B, C, H * W).permute(0, 2, 1)  # (B, HW, C)
        k = k.reshape(B, C, H * W).permute(0, 2, 1)
        v = v.reshape(B, C, H * W).permute(0, 2, 1)
        
        scale = 1.0 / np.sqrt(C)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v  # (B, HW, C)
        out = out.permute(0, 2, 1).reshape(B, C, H, W)
        return out

    def forward(self, feat_a, feat_b):
        # feat_a: (B, C_a, H, W), feat_b: (B, C_b, H, W)
        
        # Project to common dim
        a = self.proj_a(feat_a)
        b = self.proj_b(feat_b)
        
        # Global average pooling
        global_a = a.mean(dim=[2, 3])  # (B, D)
        global_b = b.mean(dim=[2, 3])
        
        # Cross-attention: A attends to B, B attends to A
        qa = self.q_proj(a)
        kb = self.k_proj(b)
        vb = self.v_proj(b)
        attn_ab = self._cross_attention(qa, kb, vb)
        
        qb = self.q_proj(b)
        ka = self.k_proj(a)
        va = self.v_proj(a)
        attn_ba = self._cross_attention(qb, ka, va)
        
        # Combine attention outputs
        spatial_out = self.out_proj(attn_ab + attn_ba)  # (B, D, H, W)
        
        # Spatial global pool
        spatial_global = spatial_out.mean(dim=[2, 3])  # (B, D)
        
        # Gate: learn to combine global and spatial info
        gate_input = torch.cat([global_a, global_b, spatial_global], dim=1)  # (B, 3D)
        gate = self.gate(gate_input)  # (B, D)
        
        # Final fused vector: gate * spatial_global + (1-gate) * concat_global
        concat_global = torch.cat([global_a, global_b], dim=1)  # (B, 2D)
        # Project concat_global to D for combination
        # Actually, let's just use the gate to blend
        # Simpler: final = gate * spatial_global + (1-gate) * mean(global_a, global_b)
        mean_global = (global_a + global_b) / 2.0  # (B, D)
        
        fused = gate * spatial_global + (1 - gate) * mean_global
        fused = self.ln(fused)
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "GatedSpatialGlobalFusion"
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
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        
        with torch.no_grad():
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            # Align spatial dimensions
            if feat_a.shape[2:] != feat_b.shape[2:]:
                if feat_a.shape[2] < feat_b.shape[2]:
                    feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
                else:
                    feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
        dim_out = 256
        self.fusion = GatedSpatialGlobalFusion(dim_a, dim_b, dim_out).to(self.device)
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)
        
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
        
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        if feat_a.shape[2:] != feat_b.shape[2:]:
            if feat_a.shape[2] < feat_b.shape[2]:
                feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
            else:
                feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
        
        fused = self.fusion(feat_a, feat_b)
        
        if is_probing: return fused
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