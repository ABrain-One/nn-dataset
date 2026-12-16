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
# Multi-Scale Feature Extractor
# -------------------------------------------------
class MultiScaleExtractor(nn.Module):
    """
    Extracts features from multiple stages of a backbone.
    For EfficientNet, we hook into the feature extractor's stages.
    """
    def __init__(self, backbone, stages_to_extract):
        super().__init__()
        self.backbone = backbone
        self.stages_to_extract = stages_to_extract
        self.hooks = {}
        
    def forward(self, x):
        # Get full feature map (last stage)
        feat_last = self.backbone(x)
        
        # For simplicity, we'll use the last feature map and create multi-scale
        # by pooling it. This is a practical approach.
        B, C, H, W = feat_last.shape
        
        # Create multi-scale features by pooling
        scales = []
        for target_size in self.stages_to_extract:
            if target_size <= 0:
                continue
            # Pool to target size
            pooled = F.adaptive_avg_pool2d(feat_last, (target_size, target_size))
            scales.append(pooled)
        
        # Concatenate along channel dimension
        if len(scales) > 0:
            return torch.cat(scales, dim=1)
        return feat_last

# -------------------------------------------------
# Improved Fusion: Cross-Attention with Multi-Scale + Gating + Normalization
# -------------------------------------------------
class AdvancedFusion(nn.Module):
    """
    Combines:
    1. Multi-scale feature extraction from both backbones
    2. Channel projection to common dimension
    3. Bidirectional Cross-Attention
    4. Gated fusion with learned normalization
    5. Global pooling
    """
    def __init__(self, dim_a, dim_b, dim_out=256, heads=8, num_scales=3):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        self.num_scales = num_scales
        
        # Multi-scale target sizes
        self.scales = [14, 7, 4] if num_scales == 3 else [14]
        
        # Projections for each scale
        self.proj_a = nn.ModuleList([nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False) for _ in range(num_scales)])
        self.proj_b = nn.ModuleList([nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False) for _ in range(num_scales)])
        
        # Cross-Attention (shared across scales for parameter efficiency)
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
        
        # Normalization
        self.ln_a = nn.LayerNorm(dim_out)
        self.ln_b = nn.LayerNorm(dim_out)
        
        # Scale-wise attention weights (learned)
        self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        # Initialize gate bias to 0 for balanced start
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
        # feat_a, feat_b: (B, C_a, H, W) and (B, C_b, H, W)
        
        # Create multi-scale features
        a_scales = []
        b_scales = []
        
        for i, target_size in enumerate(self.scales):
            # Pool to target size
            a_pooled = F.adaptive_avg_pool2d(feat_a, (target_size, target_size))
            b_pooled = F.adaptive_avg_pool2d(feat_b, (target_size, target_size))
            
            # Project to common dimension
            a_proj = self.proj_a[i](a_pooled)
            b_proj = self.proj_b[i](b_pooled)
            
            a_scales.append(a_proj)
            b_scales.append(b_proj)
        
        # Process each scale with cross-attention
        fused_scales = []
        for i in range(len(a_scales)):
            a = a_scales[i]
            b = b_scales[i]
            
            # Cross-attention
            qa = self.q_a(a)
            kb = self.k_b(b)
            vb = self.v_b(b)
            attn_1 = self._attention(qa, kb, vb)
            
            qb = self.q_b(b)
            ka = self.k_a(a)
            va = self.v_a(a)
            attn_2 = self._attention(qb, ka, va)
            
            out_1 = self.out_proj(attn_1)
            out_2 = self.out_proj(attn_2)
            
            a = a + out_1
            b = b + out_2
            
            # LayerNorm
            a_ln = self.ln_a(a.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            b_ln = self.ln_b(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            
            # Gated fusion
            cat_ab = torch.cat([a_ln, b_ln], dim=1)
            gate = self.gate(cat_ab)
            fused = gate * a_ln + (1 - gate) * b_ln
            
            fused_scales.append(fused)
        
        # Weighted sum of scales (learned)
        weights = F.softmax(self.scale_weights, dim=0)
        fused_vec = torch.zeros_like(fused_scales[0][:, :, 0, 0])
        for i, fs in enumerate(fused_scales):
            pooled = fs.mean(dim=[2, 3])
            fused_vec = fused_vec + weights[i] * pooled
        
        return fused_vec

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScaleCrossAttention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=2 to get spatial features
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
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            dim_out = 256
            num_scales = 3
        
        self.fusion = AdvancedFusion(dim_a, dim_b, dim_out, heads=8, num_scales=num_scales).to(self.device)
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