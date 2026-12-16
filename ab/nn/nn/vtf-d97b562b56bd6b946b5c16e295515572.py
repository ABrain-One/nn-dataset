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
# Fusion: Multi-Scale Gated Fusion with Lightweight Cross-Attention
# -------------------------------------------------
class MultiScaleGatedFusion(nn.Module):
    """
    Combines spatial cross-attention (on 8x8 maps) with global pooled vectors.
    
    Strategy:
    1. Project both backbones' spatial features to a common dim.
    2. Compute a lightweight cross-attention (single head, low dim) on spatial maps.
    3. Also compute global pooled vectors from both.
    4. Fuse: gated combination of [cross-att spatial pool, global_a, global_b].
    5. The gate is learned from the concatenated features.
    
    Initialization: gate bias set so initial output ≈ weighted average preserving pretrained features.
    """
    def __init__(self, dim_a, dim_b, dim_out=256):
        super().__init__()
        self.dim_out = dim_out
        
        # Spatial projections (1x1 conv to align channels)
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Lightweight single-head cross-attention on spatial maps
        # A attends to B
        self.q_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # B attends to A
        self.q_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # Output projection for attention
        self.attn_out = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # Global pooling projections (1x1 conv then pool)
        self.gp_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.gp_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Fusion MLP: input is [attn_pool_a, attn_pool_b, gp_a, gp_b] = 4*dim_out
        # Output is a gate (dim_out) and a fused vector (dim_out)
        self.fuse_mlp = nn.Sequential(
            nn.Linear(dim_out * 4, dim_out * 2, bias=True),
            nn.GELU(),
            nn.Linear(dim_out * 2, dim_out * 2, bias=True),
        )
        
        # We split the output: first dim_out is gate (sigmoid), second is fused
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Initialize the last layer of fuse_mlp so that:
        # - gate (first dim_out) starts at 0.5 (sigmoid(0)=0.5)
        # - fused (second dim_out) starts as zero (identity-like)
        last_layer = self.fuse_mlp[-1]
        # Zero out the weight for the "fused" part to start near zero
        # The gate part: we want sigmoid output ~0.5, so bias=0 is fine
        # The fused part: we want it to start as a simple average, so init weights small
        with torch.no_grad():
            # Split: first half of output is gate, second half is fused
            half = last_layer.out_features // 2
            # For gate: keep kaiming, bias=0 -> sigmoid(0)=0.5
            # For fused: scale weights to be small so initial contribution is small
            last_layer.weight.data[half:] *= 0.1
            last_layer.bias.data[half:] = 0.0
    
    def _cross_attention(self, q, k, v):
        """Single-head cross-attention on spatial maps (B, C, H, W)."""
        B, C, H, W = q.shape
        # Flatten spatial
        q = q.reshape(B, C, H * W).permute(0, 2, 1)  # (B, HW, C)
        k = k.reshape(B, C, H * W).permute(0, 2, 1)
        v = v.reshape(B, C, H * W).permute(0, 2, 1)
        
        scale = 1.0 / np.sqrt(C)
        attn = torch.bmm(q, k.transpose(1, 2)) * scale  # (B, HW, HW)
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(attn, v)  # (B, HW, C)
        
        # Reshape back
        out = out.permute(0, 2, 1).reshape(B, C, H, W)
        return out
    
    def forward(self, feat_a, feat_b):
        # feat_a: (B, dim_a, H, W), feat_b: (B, dim_b, H, W)
        
        # 1. Project to common spatial dim
        a = self.proj_a(feat_a)  # (B, dim_out, H, W)
        b = self.proj_b(feat_b)  # (B, dim_out, H, W)
        
        # 2. Cross-attention
        attn_ab = self._cross_attention(self.q_a(a), self.k_b(b), self.v_b(b))
        attn_ba = self._cross_attention(self.q_b(b), self.k_a(a), self.v_a(a))
        
        # Output projection + residual
        attn_ab = a + self.attn_out(attn_ab)
        attn_ba = b + self.attn_out(attn_ba)
        
        # 3. Global pooling of attention outputs
        pool_ab = attn_ab.mean(dim=[2, 3])  # (B, dim_out)
        pool_ba = attn_ba.mean(dim=[2, 3])
        
        # 4. Global pooling of original features
        gp_a = self.gp_a(feat_a).mean(dim=[2, 3])  # (B, dim_out)
        gp_b = self.gp_b(feat_b).mean(dim=[2, 3])
        
        # 5. Concatenate all four vectors
        all_feats = torch.cat([pool_ab, pool_ba, gp_a, gp_b], dim=1)  # (B, 4*dim_out)
        
        # 6. Fusion MLP
        fused_out = self.fuse_mlp(all_feats)  # (B, 2*dim_out)
        gate = torch.sigmoid(fused_out[:, :self.dim_out])
        fused = fused_out[:, self.dim_out:]
        
        # Combine: gated mix of the pooled features + fused correction
        base = gate * gp_a + (1 - gate) * gp_b
        final = base + fused
        
        return final

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScaleGatedFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=2 to get spatial features (8x8 for 256x256)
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
            
            # Ensure spatial alignment
            if feat_a.shape[2:] != feat_b.shape[2:]:
                if feat_a.shape[2] < feat_b.shape[2]:
                    feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
                else:
                    feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            dim_out = 256
        
        self.fusion = MultiScaleGatedFusion(dim_a, dim_b, dim_out).to(self.device)
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)
        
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
        
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Align spatial dimensions if necessary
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