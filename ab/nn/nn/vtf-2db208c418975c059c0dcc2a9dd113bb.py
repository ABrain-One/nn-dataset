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
# SE Block for Channel Attention
# -------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Linear(dim, dim // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        s = self.squeeze(x).view(b, c)
        s = self.excite(s).view(b, c, 1, 1)
        return x * s

# -------------------------------------------------
# Fusion: Spatial Cross-Attention + Multi-Scale Pooling
# -------------------------------------------------
class FusionModule(nn.Module):
    def __init__(self, dim_a, dim_b, dim_out=256, heads=8):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        
        # Project to common dimension
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Cross-Attention
        self.q_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        self.q_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        self.out_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        
        # Gating
        self.gate = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # SE block on fused features
        self.se = SEBlock(dim_out, reduction=4)
        
        # Multi-scale pooling: combine GAP and weighted spatial pooling
        self.pool_weights = nn.Parameter(torch.ones(2) * 0.5)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
        # Initialize gate to start near 0.5
        if hasattr(self.gate, '0') and hasattr(self.gate[0], 'bias') and self.gate[0].bias is not None:
            nn.init.zeros_(self.gate[0].bias)

    def _attention(self, q, k, v):
        B, C, H, W = q.shape
        H_heads = self.heads
        hd = self.head_dim
        
        q = q.reshape(B, H_heads, hd, H, W).permute(0, 1, 3, 2, 4).reshape(B, H_heads, H*W, hd)
        k = k.reshape(B, H_heads, hd, H, W).permute(0, 1, 3, 2, 4).reshape(B, H_heads, H*W, hd)
        v = v.reshape(B, H_heads, hd, H, W).permute(0, 1, 3, 2, 4).reshape(B, H_heads, H*W, hd)
        
        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        
        out = out.reshape(B, H_heads, H, W, hd).permute(0, 1, 4, 2, 3).reshape(B, C, H, W)
        return out

    def forward(self, feat_a, feat_b):
        a = self.proj_a(feat_a)
        b = self.proj_b(feat_b)
        
        # Cross attention
        qa, kb, vb = self.q_a(a), self.k_b(b), self.v_b(b)
        attn_1 = self._attention(qa, kb, vb)
        
        qb, ka, va = self.q_b(b), self.k_a(a), self.v_a(a)
        attn_2 = self._attention(qb, ka, va)
        
        out_1 = self.out_proj(attn_1)
        out_2 = self.out_proj(attn_2)
        
        a = a + out_1
        b = b + out_2
        
        # Gated fusion
        cat_ab = torch.cat([a, b], dim=1)
        gate = self.gate(cat_ab)
        fused = gate * a + (1 - gate) * b
        
        # SE channel attention
        fused = self.se(fused)
        
        # Multi-scale pooling: GAP + learned weighted spatial mean
        gap = fused.mean(dim=[2, 3])
        # Spatial mean (same as GAP here, but we can also do max)
        max_pool = fused.max(dim=2)[0].max(dim=2)[0]
        
        # Weighted combination
        w = F.softmax(self.pool_weights, dim=0)
        fused_vec = w[0] * gap + w[1] * max_pool
        
        return fused_vec

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SpatialCrossAttention_MultiScale"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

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
            
            if feat_a.shape[2:] != feat_b.shape[2:]:
                if feat_a.shape[2] < feat_b.shape[2]:
                    feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
                else:
                    feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            dim_out = 256
        
        self.fusion = FusionModule(dim_a, dim_b, dim_out, heads=8).to(self.device)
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