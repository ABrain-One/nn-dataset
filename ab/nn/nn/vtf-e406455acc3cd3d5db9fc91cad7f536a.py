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
# Fusion Module
# -------------------------------------------------
class SpatialCrossAttentionFusion(nn.Module):
    def __init__(self, dim_a, dim_b, dim_out=512, heads=8):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        
        # Project spatial features to a common dimension
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Cross Attention Components
        # Query from A, Key/Value from B
        self.q_a = nn.Linear(dim_out, dim_out, bias=False)
        self.k_b = nn.Linear(dim_out, dim_out, bias=False)
        self.v_b = nn.Linear(dim_out, dim_out, bias=False)
        
        # Query from B, Key/Value from A
        self.q_b = nn.Linear(dim_out, dim_out, bias=False)
        self.k_a = nn.Linear(dim_out, dim_out, bias=False)
        self.v_a = nn.Linear(dim_out, dim_out, bias=False)
        
        self.out_proj = nn.Linear(dim_out, dim_out, bias=False)
        
        self.ln1 = nn.LayerNorm(dim_out)
        self.ln2 = nn.LayerNorm(dim_out)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim_out, dim_out * 2),
            nn.GELU(),
            nn.Linear(dim_out * 2, dim_out)
        )
        
        # Final Projection to Classifier Input
        self.final_proj = nn.Linear(dim_out * 2, dim_out)
        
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

    def forward(self, x_a, x_b):
        # x_a, x_b: (B, C, H, W)
        B, C_a, H_a, W_a = x_a.shape
        B, C_b, H_b, W_b = x_b.shape
        
        # Project to common dim
        fa = self.proj_a(x_a)
        fb = self.proj_b(x_b)
        
        # Flatten spatial dims
        L_a = fa.shape[2] * fa.shape[3]
        L_b = fb.shape[2] * fb.shape[3]
        
        fa_flat = fa.flatten(2).transpose(1, 2) # (B, L_a, D)
        fb_flat = fb.flatten(2).transpose(1, 2) # (B, L_b, D)
        
        # Cross Attention
        # A attends to B
        qa = self.q_a(fa_flat)
        kb = self.k_b(fb_flat)
        vb = self.v_b(fb_flat)
        attn_1 = self._attention(qa, kb, vb)
        
        # B attends to A
        qb = self.q_b(fb_flat)
        ka = self.k_a(fa_flat)
        va = self.v_a(fa_flat)
        attn_2 = self._attention(qb, ka, va)
        
        out_1 = self.out_proj(attn_1)
        out_2 = self.out_proj(attn_2)
        
        # Residual + LN
        fa_flat = self.ln1(fa_flat + out_1)
        fb_flat = self.ln2(fb_flat + out_2)
        
        # FFN
        fa_flat = self.ffn(fa_flat)
        fb_flat = self.ffn(fb_flat)
        
        # Pool
        vec_a = fa_flat.mean(dim=1)
        vec_b = fb_flat.mean(dim=1)
        
        fused = torch.cat([vec_a, vec_b], dim=1)
        fused = self.final_proj(fused)
        
        return fused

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
            
            dim_out = 512
            
        self.fusion = SpatialCrossAttentionFusion(dim_a, dim_b, dim_out, heads=8).to(self.device)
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