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
# Multi-Scale Feature Extractor with Gated Fusion
# -------------------------------------------------
class MultiScaleGatedFusion(nn.Module):
    """
    Takes multi-scale pooled features from two backbones and fuses them
    using a combination of cross-attention and gated bilinear fusion.
    """
    def __init__(self, dim_a_scales, dim_b_scales, dim_out=512):
        super().__init__()
        self.dim_out = dim_out
        self.n_a = len(dim_a_scales)
        self.n_b = len(dim_b_scales)
        
        # Project each scale to common dimension
        self.proj_a = nn.ModuleList([
            nn.Linear(d, dim_out) for d in dim_a_scales
        ])
        self.proj_b = nn.ModuleList([
            nn.Linear(d, dim_out) for d in dim_b_scales
        ])
        
        # Learnable scale weights (softmax over scales)
        self.scale_weight_a = nn.Parameter(torch.zeros(self.n_a))
        self.scale_weight_b = nn.Parameter(torch.zeros(self.n_b))
        
        # Cross-attention: A attends to B
        self.q_a = nn.Linear(dim_out, dim_out)
        self.k_b = nn.Linear(dim_out, dim_out)
        self.v_b = nn.Linear(dim_out, dim_out)
        
        # Reverse cross-attention: B attends to A
        self.q_b = nn.Linear(dim_out, dim_out)
        self.k_a = nn.Linear(dim_out, dim_out)
        self.v_a = nn.Linear(dim_out, dim_out)
        
        self.out_proj = nn.Linear(dim_out, dim_out)
        
        # Gated bilinear fusion
        self.gate_a = nn.Linear(dim_out, dim_out)
        self.gate_b = nn.Linear(dim_out, dim_out)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim_out, dim_out * 2),
            nn.GELU(),
            nn.Linear(dim_out * 2, dim_out)
        )
        
        self.ln1 = nn.LayerNorm(dim_out)
        self.ln2 = nn.LayerNorm(dim_out)
        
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
        
        # Initialize gate biases to 0.5 (sigmoid(0)=0.5) for balanced start
        nn.init.zeros_(self.gate_a.bias)
        nn.init.zeros_(self.gate_b.bias)
        
        # Initialize out_proj to near-identity for residual stability
        with torch.no_grad():
            self.out_proj.weight.fill_(0)
            nn.init.eye_(self.out_proj.weight[:self.dim_out, :self.dim_out])
            nn.init.zeros_(self.out_proj.bias)
    
    def _weighted_pool(self, features, proj_list, scale_weight):
        """Compute weighted sum of projected features across scales."""
        weights = F.softmax(scale_weight, dim=0)
        out = torch.zeros(features[0].size(0), self.dim_out, device=features[0].device)
        for i, feat in enumerate(features):
            proj = proj_list[i](feat)
            out = out + weights[i] * proj
        return out
    
    def _attention(self, q, k, v):
        B, L, D = q.shape
        H = 8
        hd = D // H
        
        q = q.reshape(B, L, H, hd).permute(0, 2, 1, 3)
        k = k.reshape(B, L, H, hd).permute(0, 2, 1, 3)
        v = v.reshape(B, L, H, hd).permute(0, 2, 1, 3)
        
        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(B, L, D)
        return out
    
    def forward(self, a_scales, b_scales):
        # a_scales: list of (B, C_i) pooled features from backbone A
        # b_scales: list of (B, C_j) pooled features from backbone B
        
        # Weighted multi-scale aggregation
        a = self._weighted_pool(a_scales, self.proj_a, self.scale_weight_a).unsqueeze(1)  # (B, 1, D)
        b = self._weighted_pool(b_scales, self.proj_b, self.scale_weight_b).unsqueeze(1)  # (B, 1, D)
        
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
        
        # Residual + LN
        a = self.ln1(a + out_1)
        b = self.ln2(b + out_2)
        
        # FFN
        a = self.ffn(a)
        b = self.ffn(b)
        
        a = a.squeeze(1)
        b = b.squeeze(1)
        
        # Gated bilinear fusion
        g_a = torch.sigmoid(self.gate_a(a))
        g_b = torch.sigmoid(self.gate_b(b))
        fused = g_a * a * g_b * b + (1 - g_a) * a + (1 - g_b) * b
        
        return fused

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
            feat_a = self.backbone_a(dummy)  # (1, C_a, H_a, W_a)
            feat_b = self.backbone_b(dummy)  # (1, C_b, H_b, W_b)
            
            # Get multi-scale features by also pooling at different spatial resolutions
            # Final spatial: (C, H, W)
            # We'll use the final spatial features and also a downsampled version
            dim_a_final = feat_a.shape[1]
            dim_b_final = feat_b.shape[1]
            
            # For multi-scale, we'll use:
            # Scale 1: Full spatial pooled
            # Scale 2: Downsampled by 2 then pooled
            dim_a_scales = [dim_a_final]
            dim_b_scales = [dim_b_final]
            
            # Add a coarser scale by pooling at 2x2
            if feat_a.shape[2] >= 2 and feat_a.shape[3] >= 2:
                dim_a_scales.append(dim_a_final)  # Same channels, just different spatial pooling
            if feat_b.shape[2] >= 2 and feat_b.shape[3] >= 2:
                dim_b_scales.append(dim_b_final)
            
            dim_out = 512
        
        self.fusion = MultiScaleGatedFusion(dim_a_scales, dim_b_scales, dim_out).to(self.device)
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

    def _get_multi_scale_pooled(self, feat):
        """Get multi-scale pooled features from a 4D feature map."""
        # Scale 1: Global average pool
        pool1 = feat.mean(dim=[2, 3])
        
        # Scale 2: Pool at half resolution then average
        if feat.shape[2] >= 2 and feat.shape[3] >= 2:
            feat_half = F.adaptive_avg_pool2d(feat, (feat.shape[2] // 2, feat.shape[3] // 2))
            pool2 = feat_half.mean(dim=[2, 3])
        else:
            pool2 = pool1
        
        return [pool1, pool2]

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Multi-scale pooled features
        a_scales = self._get_multi_scale_pooled(feat_a)
        b_scales = self._get_multi_scale_pooled(feat_b)
        
        fused = self.fusion(a_scales, b_scales)
        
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