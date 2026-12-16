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
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Multi-Scale Pooling Module
# -------------------------------------------------
class MultiScalePooling(nn.Module):
    """Combines global average pooling with learned spatial attention-weighted pooling."""
    def __init__(self, in_channels):
        super().__init__()
        # Learn a spatial attention map: 1x1 conv to 1 channel
        self.spatial_attn = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)
        
    def forward(self, x):
        # x: (B, C, H, W)
        # Global average pooling
        gap = x.mean(dim=[2, 3])  # (B, C)
        
        # Spatial attention weighted pooling
        attn_map = torch.sigmoid(self.spatial_attn(x))  # (B, 1, H, W)
        # Weighted average pooling
        sap = (x * attn_map).mean(dim=[2, 3])  # (B, C)
        
        # Concatenate
        return torch.cat([gap, sap], dim=1)  # (B, 2C)

# -------------------------------------------------
# Gated Fusion Module
# -------------------------------------------------
class GatedFusion(nn.Module):
    """Gated fusion with SE recalibration."""
    def __init__(self, dim_a, dim_b, fusion_dim=512, reduction=8):
        super().__init__()
        self.fusion_dim = fusion_dim
        
        # Project each branch to common dimension
        self.proj_a = nn.Linear(dim_a, fusion_dim, bias=True)
        self.proj_b = nn.Linear(dim_b, fusion_dim, bias=True)
        
        # Gating mechanism: sigmoid(Linear(concat[proj_a, proj_b]))
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim, bias=True),
            nn.Sigmoid()
        )
        
        # SE recalibration on fused
        hidden = max(fusion_dim // reduction, 16)
        self.se_fc1 = nn.Linear(fusion_dim, hidden, bias=True)
        self.se_fc2 = nn.Linear(hidden, fusion_dim, bias=True)
        
        # Layer norm for stability
        self.norm = nn.LayerNorm(fusion_dim)
        
    def forward(self, x_a, x_b):
        # Project
        pa = self.proj_a(x_a)  # (B, fusion_dim)
        pb = self.proj_b(x_b)  # (B, fusion_dim)
        
        # Gate
        g = self.gate(torch.cat([pa, pb], dim=1))  # (B, fusion_dim)
        
        # Gated combination
        fused = g * pa + (1 - g) * pb  # (B, fusion_dim)
        
        # SE recalibration
        h = self.se_fc1(fused)
        h = nn.GELU()(h)
        h = self.se_fc2(h)
        h = nn.Sigmoid()(h)
        fused = fused * h
        
        # Layer norm
        fused = self.norm(fused)
        
        return fused

# -------------------------------------------------
# Net (Gated Multi-Scale Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Gated_MultiScale_Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.dropout_prob = dropout_prob

        # --- Backbones ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # We'll determine dimensions dynamically
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)
        
        # Initialize new parameters
        self._init_params()

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Get spatial outputs from backbones
            feat_a = self.backbone_a(dummy)  # (1, C_a, H_a, W_a)
            feat_b = self.backbone_b(dummy)  # (1, C_b, H_b, W_b)
            
            ch_a = feat_a.shape[1]
            ch_b = feat_b.shape[1]
            
            # Multi-scale pooling doubles the channels
            dim_a = ch_a * 2
            dim_b = ch_b * 2
            
            # Create modules
            self.ms_pool_a = MultiScalePooling(ch_a).to(self.device)
            self.ms_pool_b = MultiScalePooling(ch_b).to(self.device)
            
            # Gated fusion
            fusion_dim = 512
            self.fusion = GatedFusion(dim_a, dim_b, fusion_dim=fusion_dim, reduction=8).to(self.device)
            
            # Classifier
            self.classifier = nn.Linear(fusion_dim, num_classes).to(self.device)
            
            self.fusion_dim = fusion_dim
            self.ch_a = ch_a
            self.ch_b = ch_b

        self.train()

    def _init_params(self):
        for name, param in self.named_parameters():
            if 'ms_pool' in name or 'fusion' in name or 'classifier' in name:
                if param.dim() >= 2:
                    nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                elif param.dim() == 1:
                    nn.init.zeros_(param)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get spatial feature maps from both backbones
        feat_a = self.backbone_a(x)  # (B, C_a, H_a, W_a)
        feat_b = self.backbone_b(x)  # (B, C_b, H_b, W_b)
        
        # Multi-scale pooling: GAP + spatial attention weighted pooling
        f_a = self.ms_pool_a(feat_a)  # (B, 2*C_a)
        f_b = self.ms_pool_b(feat_b)  # (B, 2*C_b)
        
        # Gated fusion with SE recalibration
        fused = self.fusion(f_a, f_b)  # (B, fusion_dim)
        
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