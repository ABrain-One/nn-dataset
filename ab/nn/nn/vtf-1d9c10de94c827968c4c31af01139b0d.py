import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Lightweight Cross-Attention Module
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim_global, dim_spatial, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_spatial // num_heads
        
        # Project global features to spatial dimension
        self.global_proj = nn.Linear(dim_global, dim_spatial)
        
        # Cross-attention: query from spatial, key/value from global
        self.q_proj = nn.Linear(dim_spatial, dim_spatial)
        self.k_proj = nn.Linear(dim_spatial, dim_spatial)
        self.v_proj = nn.Linear(dim_spatial, dim_spatial)
        
        # Output projection
        self.out_proj = nn.Linear(dim_spatial, dim_spatial)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim_spatial, dim_spatial * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_spatial * 2, dim_spatial),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(dim_spatial)
        self.norm2 = nn.LayerNorm(dim_spatial)
        
    def forward(self, global_feat, spatial_feat):
        """
        global_feat: (B, dim_global)
        spatial_feat: (B, L, dim_spatial) where L = H*W
        """
        B, L, D = spatial_feat.shape
        
        # Project global to spatial dim
        g_proj = self.global_proj(global_feat)  # (B, dim_spatial)
        g_proj = g_proj.unsqueeze(1).expand(B, L, D)  # (B, L, D)
        
        # Cross-attention
        q = self.q_proj(spatial_feat)  # (B, L, D)
        k = self.k_proj(g_proj)        # (B, L, D)
        v = self.v_proj(g_proj)        # (B, L, D)
        
        # Multi-head attention
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        out = self.out_proj(out)
        
        # Residual + FFN
        out = self.norm1(spatial_feat + out)
        out = self.norm2(out + self.ffn(out))
        
        return out

# -------------------------------------------------
# Net (Cross-Attention Multi-Scale Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttn_MultiScale_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.stored_dropout = dropout_prob

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (Strong global semantic features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Lightweight, different inductive bias, good local texture)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Head Initialization ---
        self.cross_attn = None
        self.spatial_refiner = None
        self.classifier = None
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dropout_prob = self.stored_dropout

        with torch.no_grad():
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A: Global features
            out_a = self.backbone_a(dummy)
            f_a = adaptive_pool_flatten(out_a)
            dim_a = f_a.shape[1]
            
            # Probe B: Spatial features
            out_b = self.backbone_b(dummy)
            if out_b.dim() == 2:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            
            # Align B to 14x14 for spatial processing
            if out_b.shape[-1] != 14:
                out_b = torch.nn.functional.interpolate(out_b, size=(14, 14), mode='nearest')
            
            dim_b_spatial = out_b.shape[1]
            h_b, w_b = out_b.shape[2], out_b.shape[3]
            L = h_b * w_b  # 196
            
            # Build Spatial Refiner (lightweight CNN on B's features)
            self.spatial_refiner = nn.Sequential(
                nn.Conv2d(dim_b_spatial, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob)
            )
            
            # Cross-Attention Fusion
            self.cross_attn = CrossAttentionFusion(
                dim_global=dim_a,
                dim_spatial=128,
                num_heads=4,
                dropout=dropout_prob
            )
            
            # Final classifier: fuse global + refined spatial
            total_dim = dim_a + 128
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.spatial_refiner, self.cross_attn, self.classifier]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
            nn.init.zeros_(self.classifier.bias)

        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Global features from Backbone A
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. Spatial features from Backbone B
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        
        # Align spatial size to 14x14
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
        
        # Refine spatial features
        x_b = self.spatial_refiner(x_b)  # (B, 128, 14, 14)
        
        # Reshape to sequence for cross-attention
        B, C, H, W = x_b.shape
        x_b_seq = x_b.flatten(2).transpose(1, 2)  # (B, 196, 128)
        
        # 3. Cross-Attention Fusion
        # Global features guide the spatial features
        x_b_fused = self.cross_attn(f_a, x_b_seq)  # (B, 196, 128)
        
        # Pool fused spatial features
        f_b = x_b_fused.mean(dim=1)  # (B, 128)
        
        # 4. Final Fusion
        fused = torch.cat([f_a, f_b], dim=1)
        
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