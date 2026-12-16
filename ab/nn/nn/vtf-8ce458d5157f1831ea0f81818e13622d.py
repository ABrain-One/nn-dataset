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
# Hybrid Fusion: Global B3 + Spatial Cross-Attention from B1
# -------------------------------------------------
class HybridFusion(nn.Module):
    def __init__(self, dim_a, dim_b, dim_out=256, heads=4, dropout=0.1):
        super().__init__()
        self.dim_a = dim_a
        self.dim_b = dim_b
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        self.dropout = dropout
        
        # Project B1 spatial features to common dim
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Project B3 global vector to common dim
        self.proj_a = nn.Linear(dim_a, dim_out)
        
        # Cross-attention: B1 spatial tokens (Q) attend to B3 context (K, V)
        self.q = nn.Linear(dim_out, dim_out, bias=False)
        self.k = nn.Linear(dim_out, dim_out, bias=False)
        self.v = nn.Linear(dim_out, dim_out, bias=False)
        self.out_proj = nn.Linear(dim_out, dim_out, bias=False)
        
        # Gated pooling of B1 spatial features
        self.pool_gate = nn.Sequential(
            nn.Linear(dim_out * 2, dim_out, bias=False),
            nn.Sigmoid()
        )
        
        # Final gated fusion
        self.fuse_gate = nn.Sequential(
            nn.Linear(dim_out * 2, dim_out, bias=False),
            nn.Sigmoid()
        )
        
        self.ln = nn.LayerNorm(dim_out)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        if hasattr(self.pool_gate, '0') and self.pool_gate[0].bias is not None:
            nn.init.zeros_(self.pool_gate[0].bias)
        if hasattr(self.fuse_gate, '0') and self.fuse_gate[0].bias is not None:
            nn.init.zeros_(self.fuse_gate[0].bias)
    
    def _cross_attention(self, query, key, value):
        B, N, C = query.shape
        H = self.heads
        hd = self.head_dim
        
        q = self.q(query).reshape(B, N, H, hd).permute(0, 2, 1, 3)
        k = self.k(key).reshape(B, 1, H, hd).permute(0, 2, 1, 3)
        v = self.v(value).reshape(B, 1, H, hd).permute(0, 2, 1, 3)
        
        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)
        
        return self.out_proj(out)
    
    def forward(self, feat_a, feat_b):
        B = feat_a.shape[0]
        
        b_proj = self.proj_b(feat_b)
        H, W = b_proj.shape[2], b_proj.shape[3]
        b_tokens = b_proj.flatten(2).permute(0, 2, 1)
        
        a_proj = self.proj_a(feat_a)
        a_context = a_proj.unsqueeze(1)
        
        attn_out = self._cross_attention(b_tokens, a_context, a_context)
        
        b_pooled = b_tokens.mean(dim=1)
        b_attn_pooled = attn_out.mean(dim=1)
        
        gate_in = torch.cat([b_pooled, b_attn_pooled], dim=1)
        gate = self.pool_gate(gate_in)
        b_fused = gate * b_pooled + (1 - gate) * b_attn_pooled
        
        b_fused = self.ln(b_fused)
        
        a_proj_ln = self.ln(a_proj)
        fuse_in = torch.cat([a_proj_ln, b_fused], dim=1)
        fuse_gate = self.fuse_gate(fuse_in)
        
        fused = fuse_gate * a_proj_ln + (1 - fuse_gate) * b_fused
        
        final = torch.cat([feat_a, fused], dim=1)
        
        return final

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "HybridFusion"
        self.use_amp = prm.get("use_amp", False)
        self.dropout_prob = float(prm.get('dropout', 0.1))

        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=1).to(device)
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
        
        self.fusion = HybridFusion(dim_a, dim_b, dim_out, heads=4, dropout=self.dropout_prob).to(self.device)
        
        self.classifier = nn.Linear(dim_a + dim_out, num_classes).to(self.device)
        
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
        if feat_a.dim() == 4:
            feat_a = adaptive_pool_flatten(feat_a)
        
        feat_b = self.backbone_b(x)
        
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