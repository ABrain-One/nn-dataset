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
# Lightweight Fusion Module
# -------------------------------------------------
class HybridFusion(nn.Module):
    """
    Fuses B3 spatial features (projected down) with B1 spatial features using
    a single cross-attention pass, then combines with B3's global pooled vector.
    
    Input: feat_a (B, C_a, H, W), feat_b (B, C_b, H, W), pooled_a (B, C_a)
    Output: fused vector (B, dim_out + C_a)
    """
    def __init__(self, dim_a, dim_b, dim_out=128, num_heads=4):
        super().__init__()
        self.dim_out = dim_out
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads
        
        # Project both to common dim
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Single cross-attention: B1 queries attend to B3 keys/values
        self.q = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # Gating: learn when to use cross-attn vs direct features
        self.gate = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # LayerNorm on channel dim
        self.ln = nn.LayerNorm(dim_out)
        
        self._init()
    
    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Gate bias to 0 => sigmoid(0)=0.5
        if hasattr(self.gate, '0') and self.gate[0].bias is not None:
            nn.init.zeros_(self.gate[0].bias)
    
    def _cross_attn(self, q, k, v):
        """Multi-head cross-attention on spatial maps (B, C, H, W)"""
        B, C, H, W = q.shape
        n_heads = self.num_heads
        hd = self.head_dim
        
        q = q.reshape(B, n_heads, hd, H, W).permute(0, 1, 3, 4, 2).reshape(B, n_heads, H*W, hd)
        k = k.reshape(B, n_heads, hd, H, W).permute(0, 1, 3, 4, 2).reshape(B, n_heads, H*W, hd)
        v = v.reshape(B, n_heads, hd, H, W).permute(0, 1, 3, 4, 2).reshape(B, n_heads, H*W, hd)
        
        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v  # (B, n_heads, HW, hd)
        
        out = out.reshape(B, n_heads, H, W, hd).permute(0, 1, 4, 2, 3).reshape(B, C, H, W)
        return out
    
    def forward(self, feat_a, feat_b, pooled_a):
        """
        feat_a: (B, C_a, H, W) - B3 spatial
        feat_b: (B, C_b, H, W) - B1 spatial
        pooled_a: (B, C_a) - B3 global pooled
        """
        a = self.proj_a(feat_a)
        b = self.proj_b(feat_b)
        
        # Cross-attention: b queries attend to a
        qa = self.q(a)
        kb = self.k(b)
        vb = self.v(b)
        # We want B1 to attend to B3: q from b, k,v from a
        # Let's do: q_b attends to k_a, v_a
        qb = self.q(b)
        ka = self.k(a)
        va = self.v(a)
        attn_out = self._cross_attn(qb, ka, va)
        
        # Output projection + residual
        out = self.out_proj(attn_out)
        b = b + out
        
        # LayerNorm
        b_ln = self.ln(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        a_ln = self.ln(a.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        # Gated combination
        cat_ab = torch.cat([a_ln, b_ln], dim=1)
        g = self.gate(cat_ab)
        fused_spatial = g * a_ln + (1 - g) * b_ln
        
        # Pool spatial
        fused_pooled = fused_spatial.mean(dim=[2, 3])
        
        # Combine with B3's global pooled (preserves strong B3 representation)
        fused = torch.cat([fused_pooled, pooled_a], dim=1)
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "HybridSpatialFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Get spatial features from both backbones (truncate=2)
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
            feat_a = self.backbone_a(dummy)  # (1, C_a, H_a, W_a)
            feat_b = self.backbone_b(dummy)  # (1, C_b, H_b, W_b)
            
            # Align spatial dims
            if feat_a.shape[2:] != feat_b.shape[2:]:
                target_size = max(feat_a.shape[2], feat_b.shape[2])
                if feat_a.shape[2] != target_size:
                    feat_a = F.interpolate(feat_a, size=(target_size, target_size), mode='bilinear', align_corners=False)
                if feat_b.shape[2] != target_size:
                    feat_b = F.interpolate(feat_b, size=(target_size, target_size), mode='bilinear', align_corners=False)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            dim_out = 128
        
        self.fusion = HybridFusion(dim_a, dim_b, dim_out, num_heads=4).to(self.device)
        # Output dim = dim_out (fused spatial pooled) + dim_a (B3 global pooled)
        self.classifier = nn.Linear(dim_out + dim_a, num_classes).to(self.device)
        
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
        
        # Align spatial
        if feat_a.shape[2:] != feat_b.shape[2:]:
            target_size = max(feat_a.shape[2], feat_b.shape[2])
            if feat_a.shape[2] != target_size:
                feat_a = F.interpolate(feat_a, size=(target_size, target_size), mode='bilinear', align_corners=False)
            if feat_b.shape[2] != target_size:
                feat_b = F.interpolate(feat_b, size=(target_size, target_size), mode='bilinear', align_corners=False)
        
        # B3 global pooled
        pooled_a = adaptive_pool_flatten(feat_a)
        
        fused = self.fusion(feat_a, feat_b, pooled_a)
        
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