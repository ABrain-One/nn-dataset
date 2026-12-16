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
class SpatialCrossAttentionFusion(nn.Module):
    def __init__(self, ch_a, ch_b, dim_out=512, heads=8):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        
        # Project spatial features to common dim
        self.proj_a = nn.Conv2d(ch_a, dim_out, kernel_size=1)
        self.proj_b = nn.Conv2d(ch_b, dim_out, kernel_size=1)
        
        # Cross-attention: A queries B, B queries A
        self.q_a = nn.Linear(dim_out, dim_out)
        self.k_b = nn.Linear(dim_out, dim_out)
        self.v_b = nn.Linear(dim_out, dim_out)
        
        self.q_b = nn.Linear(dim_out, dim_out)
        self.k_a = nn.Linear(dim_out, dim_out)
        self.v_a = nn.Linear(dim_out, dim_out)
        
        self.out_proj = nn.Linear(dim_out, dim_out)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim_out, dim_out * 2),
            nn.GELU(),
            nn.Linear(dim_out * 2, dim_out)
        )
        
        self.ln1 = nn.LayerNorm(dim_out)
        self.ln2 = nn.LayerNorm(dim_out)
        
        # Gated combination of both streams
        self.gate = nn.Sequential(
            nn.Linear(dim_out * 2, dim_out),
            nn.Sigmoid()
        )
        
        # Skip: pooled features projected to dim_out
        self.pool_proj_a = nn.Linear(ch_a, dim_out)
        self.pool_proj_b = nn.Linear(ch_b, dim_out)
        self.pool_gate = nn.Sequential(
            nn.Linear(dim_out * 2, dim_out),
            nn.Sigmoid()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Initialize cross-attention out_proj to near-zero for stable start
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)
    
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
    
    def forward(self, feat_a, feat_b, pool_a, pool_b):
        # feat_a: (B, ch_a, H, W), feat_b: (B, ch_b, H, W)
        B = feat_a.shape[0]
        
        # Project to common dim
        a = self.proj_a(feat_a)  # (B, D, H, W)
        b = self.proj_b(feat_b)  # (B, D, H, W)
        
        # Reshape to (B, L, D) for attention
        H, W = a.shape[2], a.shape[3]
        L = H * W
        
        a_seq = a.flatten(2).permute(0, 2, 1)  # (B, L, D)
        b_seq = b.flatten(2).permute(0, 2, 1)  # (B, L, D)
        
        # Cross-attention: A attends to B
        qa = self.q_a(a_seq)
        kb = self.k_b(b_seq)
        vb = self.v_b(b_seq)
        attn_1 = self._attention(qa, kb, vb)
        out_1 = self.out_proj(attn_1)
        
        # Cross-attention: B attends to A
        qb = self.q_b(b_seq)
        ka = self.k_a(a_seq)
        va = self.v_a(a_seq)
        attn_2 = self._attention(qb, ka, va)
        out_2 = self.out_proj(attn_2)
        
        # Residual + LN
        a_seq = self.ln1(a_seq + out_1)
        b_seq = self.ln2(b_seq + out_2)
        
        # FFN
        a_seq = self.ffn(a_seq)
        b_seq = self.ffn(b_seq)
        
        # Global pool the spatially-attended features
        a_pooled = a_seq.mean(dim=1)  # (B, D)
        b_pooled = b_seq.mean(dim=1)  # (B, D)
        
        # Combine spatial attention output with original pooled features
        pa = self.pool_proj_a(pool_a)  # (B, D)
        pb = self.pool_proj_b(pool_b)  # (B, D)
        
        # Gated fusion of spatial-attended and original pooled
        gate_spatial = self.gate(torch.cat([a_pooled, b_pooled], dim=1))
        fused_spatial = gate_spatial * a_pooled + (1 - gate_spatial) * b_pooled
        
        gate_pool = self.pool_gate(torch.cat([pa, pb], dim=1))
        fused_pool = gate_pool * pa + (1 - gate_pool) * pb
        
        # Final combination
        fused = fused_spatial + fused_pool
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SpatialCrossAttentionFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=2 to get spatial feature maps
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
            
            # Ensure both are 4D spatial
            if feat_a.dim() == 2:
                feat_a = feat_a.unsqueeze(-1).unsqueeze(-1)
            if feat_b.dim() == 2:
                feat_b = feat_b.unsqueeze(-1).unsqueeze(-1)
            
            # Resize to common spatial size
            if feat_a.shape[-2:] != (14, 14):
                feat_a = F.interpolate(feat_a, size=(14, 14), mode='bilinear', align_corners=False)
            if feat_b.shape[-2:] != (14, 14):
                feat_b = F.interpolate(feat_b, size=(14, 14), mode='bilinear', align_corners=False)
            
            ch_a = feat_a.shape[1]
            ch_b = feat_b.shape[1]
            
            dim_out = 512
        
        self.fusion = SpatialCrossAttentionFusion(ch_a, ch_b, dim_out=dim_out, heads=8).to(self.device)
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)
        
        # Initialize classifier with small weights for stability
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
        
        # Ensure 4D
        if feat_a.dim() == 2:
            feat_a = feat_a.unsqueeze(-1).unsqueeze(-1)
        if feat_b.dim() == 2:
            feat_b = feat_b.unsqueeze(-1).unsqueeze(-1)
        
        # Resize to common spatial size
        if feat_a.shape[-2:] != (14, 14):
            feat_a = F.interpolate(feat_a, size=(14, 14), mode='bilinear', align_corners=False)
        if feat_b.shape[-2:] != (14, 14):
            feat_b = F.interpolate(feat_b, size=(14, 14), mode='bilinear', align_corners=False)
        
        # Pooled features for skip connection
        pool_a = feat_a.mean(dim=[2, 3])
        pool_b = feat_b.mean(dim=[2, 3])
        
        fused = self.fusion(feat_a, feat_b, pool_a, pool_b)
        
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