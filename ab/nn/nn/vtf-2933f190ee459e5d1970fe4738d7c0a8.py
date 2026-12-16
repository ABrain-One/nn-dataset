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
    def __init__(self, ch_a, ch_b, dim=128, heads=4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        
        # Channel reduction to common dim
        self.proj_a = nn.Conv2d(ch_a, dim, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(ch_b, dim, kernel_size=1, bias=False)
        
        # Cross attention: A queries B (Q from A, K/V from B)
        self.q_a = nn.Linear(dim, dim, bias=False)
        self.k_b = nn.Linear(dim, dim, bias=False)
        self.v_b = nn.Linear(dim, dim, bias=False)
        
        # Cross attention: B queries A
        self.q_b = nn.Linear(dim, dim, bias=False)
        self.k_a = nn.Linear(dim, dim, bias=False)
        self.v_a = nn.Linear(dim, dim, bias=False)
        
        # Output projection (1x1 conv)
        self.out_proj_a = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.out_proj_b = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        
        # Gated fusion
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        # Light 3x3 refinement
        self.refine_a = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
        )
        self.refine_b = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
        )
        
        self.ln_a = nn.GroupNorm(8, dim)
        self.ln_b = nn.GroupNorm(8, dim)
        
        self._init()
    
    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def _spatial_to_seq(self, x):
        """(B, D, H, W) -> (B, L, D)"""
        B, D, H, W = x.shape
        return x.flatten(2).permute(0, 2, 1)
    
    def _seq_to_spatial(self, x, H, W):
        """(B, L, D) -> (B, D, H, W)"""
        B, L, D = x.shape
        return x.permute(0, 2, 1).reshape(B, D, H, W)
    
    def _multihead_attn(self, q, k, v):
        """
        q, k, v: (B, L, D) where L = H*W
        Returns: (B, L, D)
        """
        B, L, D = q.shape
        Hh = self.heads
        hd = self.head_dim
        
        # (B, L, D) -> (B, L, Hh, hd) -> (B, Hh, L, hd)
        q = q.reshape(B, L, Hh, hd).permute(0, 2, 1, 3)
        k = k.reshape(B, L, Hh, hd).permute(0, 2, 1, 3)
        v = v.reshape(B, L, Hh, hd).permute(0, 2, 1, 3)
        
        scale = 1.0 / np.sqrt(hd)
        attn = F.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
        out = attn @ v  # (B, Hh, L, hd)
        
        # (B, Hh, L, hd) -> (B, L, Hh, hd) -> (B, L, D)
        out = out.permute(0, 2, 1, 3).reshape(B, L, D)
        return out
    
    def forward(self, fa, fb):
        # fa: (B, ch_a, Ha, Wa), fb: (B, ch_b, Hb, Wb)
        H = max(fa.shape[2], fb.shape[2])
        W = max(fa.shape[3], fb.shape[3])
        
        if fa.shape[2] != H or fa.shape[3] != W:
            fa = F.interpolate(fa, size=(H, W), mode='bilinear', align_corners=False)
        if fb.shape[2] != H or fb.shape[3] != W:
            fb = F.interpolate(fb, size=(H, W), mode='bilinear', align_corners=False)
        
        a = self.proj_a(fa)  # (B, dim, H, W)
        b = self.proj_b(fb)  # (B, dim, H, W)
        
        # Convert to sequence form
        a_seq = self._spatial_to_seq(a)  # (B, L, D)
        b_seq = self._spatial_to_seq(b)  # (B, L, D)
        
        # A attends to B: Q from A, K/V from B
        qa = self.q_a(a_seq)  # (B, L, D)
        kb = self.k_b(b_seq)  # (B, L, D)
        vb = self.v_b(b_seq)  # (B, L, D)
        out1 = self._multihead_attn(qa, kb, vb)  # (B, L, D)
        
        # B attends to A
        qb = self.q_b(b_seq)
        ka = self.k_a(a_seq)
        va = self.v_a(a_seq)
        out2 = self._multihead_attn(qb, ka, va)
        
        # Back to spatial
        out1 = self._seq_to_spatial(out1, H, W)  # (B, D, H, W)
        out2 = self._seq_to_spatial(out2, H, W)
        
        # Residual + norm
        a = self.ln_a(a + self.out_proj_a(out1))
        b = self.ln_b(b + self.out_proj_b(out2))
        
        # Refine
        a = self.refine_a(a)
        b = self.refine_b(b)
        
        # Gated fusion
        gate = self.gate(torch.cat([a, b], dim=1))
        fused = gate * a + (1 - gate) * b
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SpatialCrossAttn"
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
            ch_a = feat_a.shape[1]
            ch_b = feat_b.shape[1]
            H = max(feat_a.shape[2], feat_b.shape[2])
            W = max(feat_a.shape[3], feat_b.shape[3])
            hw = (H, W)
        
        self.fusion = SpatialCrossAttention(ch_a, ch_b, dim=128, heads=4).to(self.device)
        
        # Classifier: GAP + spatial flatten
        self.classifier = nn.Linear(128 + 128 * hw[0] * hw[1], num_classes).to(self.device)
        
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
        
        fused = self.fusion(feat_a, feat_b)
        
        gap = F.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        spatial = fused.flatten(1)
        
        combined = torch.cat([gap, spatial], dim=1)
        
        if is_probing:
            return combined
        
        return self.classifier(combined)
    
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