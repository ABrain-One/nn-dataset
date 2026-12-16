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
# Advanced Fusion: Spatial Cross-Attention with Gating
# -------------------------------------------------
class SpatialCrossAttentionFusion(nn.Module):
    """
    Fuses two spatial feature maps (B, C, H, W) using:
    1. Channel projection to a common dimension.
    2. Bidirectional Cross-Attention (Query from one, Key/Value from other).
    3. Sigmoid Gating for learned feature selection.
    4. Global Average Pooling.
    """
    def __init__(self, dim_a, dim_b, dim_out=256, heads=8):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        
        # 1. Projections to align dimensions
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # 2. Cross-Attention Components
        # A attends to B
        self.q_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # B attends to A
        self.q_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # Output Projection
        self.out_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # 3. Gating Mechanism
        # Takes concatenated [a, b] -> (B, 2*D, H, W)
        self.gate = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # Normalization
        self.ln_a = nn.LayerNorm(dim_out)
        self.ln_b = nn.LayerNorm(dim_out)
        
        self._init_weights()

    def _init_weights(self):
        # Initialize to identity-like behavior to preserve pretrained features initially
        # This is crucial for one-epoch training stability.
        # We want the attention to start as a "pass-through" or simple average if possible.
        # However, standard Kaiming is usually fine if we have residual connections.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        # Specifically initialize gate bias to 0 so sigmoid(0)=0.5 (balanced start)
        if hasattr(self.gate, '0') and hasattr(self.gate[0], 'bias') and self.gate[0].bias is not None:
            nn.init.zeros_(self.gate[0].bias)
        # Actually, let's make the gate start at 0.5 by initializing bias to 0 and weight small?
        # Sigmoid(0) = 0.5. So zero bias is good.

    def _attention(self, q, k, v):
        # q, k, v: (B, C, H, W)
        B, C, H, W = q.shape
        H_heads = self.heads
        hd = self.head_dim
        
        # Reshape for multi-head
        q = q.reshape(B, H_heads, hd, H, W)
        k = k.reshape(B, H_heads, hd, H, W)
        v = v.reshape(B, H_heads, hd, H, W)
        
        # Compute Attention Scores
        # q: (B, H, hd, HW) -> transpose to (B, H, HW, hd)
        q = q.permute(0, 1, 3, 2, 4).reshape(B, H_heads, H*W, hd)
        k = k.permute(0, 1, 3, 2, 4).reshape(B, H_heads, H*W, hd)
        v = v.permute(0, 1, 3, 2, 4).reshape(B, H_heads, H*W, hd)
        
        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        
        # Weighted Sum
        out = attn @ v # (B, H, HW, hd)
        
        # Reshape back to spatial
        out = out.reshape(B, H_heads, H, W, hd)
        out = out.permute(0, 1, 4, 2, 3) # (B, H, hd, H, W)
        out = out.reshape(B, C, H, W)
        
        return out

    def forward(self, feat_a, feat_b):
        # feat_a, feat_b: (B, C_a, H, W) and (B, C_b, H, W)
        
        # 1. Project to common dimension
        a = self.proj_a(feat_a)
        b = self.proj_b(feat_b)
        
        # 2. Cross Attention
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
        
        # Output Projection + Residual
        out_1 = self.out_proj(attn_1)
        out_2 = self.out_proj(attn_2)
        
        a = a + out_1
        b = b + out_2
        
        # LayerNorm (on channel dimension)
        # Need to permute for LayerNorm
        a_ln = self.ln_a(a.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        b_ln = self.ln_b(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        # 3. Gated Fusion
        # Gate based on local features
        cat_ab = torch.cat([a_ln, b_ln], dim=1)
        gate = self.gate(cat_ab) # (B, D, H, W)
        
        fused = gate * a_ln + (1 - gate) * b_ln
        
        # 4. Global Average Pooling
        fused_vec = fused.mean(dim=[2, 3])
        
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

        # Backbones: truncate=2 to get spatial features
        # EfficientNet-B3: Output 1536 channels, spatial size depends on input.
        # EfficientNet-B1: Output 320 channels.
        # Input is 256x256.
        # B3: 256/32 = 8x8 spatial.
        # B1: 256/32 = 8x8 spatial.
        # They are aligned spatially!
        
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
                # Resize smaller to larger
                if feat_a.shape[2] < feat_b.shape[2]:
                    feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
                else:
                    feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            # Target dimension for fusion
            # We use 256 to keep parameter count low but expressive enough.
            dim_out = 256
            
        self.fusion = SpatialCrossAttentionFusion(dim_a, dim_b, dim_out, heads=8).to(self.device)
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
        
        # Align spatial dimensions if necessary (should be 8x8 for 256x256 input)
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