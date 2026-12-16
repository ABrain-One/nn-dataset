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
# Fusion Components
# -------------------------------------------------
class MultiScaleCrossAttention(nn.Module):
    """
    Fuses features from two backbones using Multi-Scale Attention Fusion (MS-CAM).
    1. Spatially aligns feature maps (resizes to 14x14).
    2. Projects to a common channel dimension.
    3. Applies MS-CAM (Channel + Spatial Attention) on the concatenated features.
    4. Pools to a global vector.
    """
    def __init__(self, dim_a, dim_b, target_dim=128, spatial_size=14):
        super().__init__()
        self.spatial_size = spatial_size
        # Project both branches to target_dim to align channels
        self.proj_a = nn.Conv2d(dim_a, target_dim, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, target_dim, kernel_size=1, bias=False)
        
        # MS-CAM Module (Channel + Spatial Attention)
        # Input is concat of A and B: 2 * target_dim channels
        mid_dim = max(8, target_dim // 2)
        
        # Channel Attention (SE-like)
        self.se_fc1 = nn.Linear(2 * target_dim, mid_dim, bias=False)
        self.se_fc2 = nn.Linear(mid_dim, 2 * target_dim, bias=False)
        
        # Spatial Attention
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        
        self.norm = nn.LayerNorm(2 * target_dim)
        self.act = nn.GELU()

    def forward(self, feat_a, feat_b):
        # feat_a: (B, C_a, H_a, W_a), feat_b: (B, C_b, H_b, W_b)
        # 1. Align spatial dimensions
        if feat_a.shape[-2:] != (self.spatial_size, self.spatial_size):
            feat_a = nn.functional.interpolate(feat_a, size=(self.spatial_size, self.spatial_size), mode='bilinear', align_corners=False)
        if feat_b.shape[-2:] != (self.spatial_size, self.spatial_size):
            feat_b = nn.functional.interpolate(feat_b, size=(self.spatial_size, self.spatial_size), mode='bilinear', align_corners=False)
            
        # 2. Project channels
        feat_a = self.proj_a(feat_a)
        feat_b = self.proj_b(feat_b)
        
        # 3. Concatenate
        x = torch.cat([feat_a, feat_b], dim=1) # (B, 2D, H, W)
        
        # 4. MS-CAM
        B, C, H, W = x.shape
        
        # Channel Attention
        z = x.mean(dim=[2, 3]) # (B, 2D)
        z = self.se_fc1(z)
        z = self.act(z)
        z = self.se_fc2(z)
        a_ch = torch.sigmoid(z).view(B, C, 1, 1) # (B, 2D, 1, 1)
        
        # Spatial Attention
        avg_pool = x.mean(dim=1, keepdim=True) # (B, 1, H, W)
        max_pool = x.max(dim=1, keepdim=True)[0] # (B, 1, H, W)
        s_in = torch.cat([avg_pool, max_pool], dim=1) # (B, 2, H, W)
        a_sp = torch.sigmoid(self.spatial_conv(s_in)) # (B, 1, H, W)
        
        # Apply Attention
        x = x * a_ch * a_sp
        
        # 5. Pool and Normalize
        x = x.mean(dim=[2, 3]) # (B, 2D)
        x = self.norm(x)
        return x

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MSA_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet-B3: features output 1280 channels at 7x7 (for 224 input)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        
        # EfficientNet-B1: features output 320 channels at 14x14 (for 224 input)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe to determine exact feature map sizes and channels
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            # Initialize Fusion Module
            # We use a target dim of 128 to keep parameters low and computation fast
            self.fusion = MultiScaleCrossAttention(dim_a, dim_b, target_dim=128, spatial_size=14).to(self.device)
            
            # Probe final fused dimension
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Extract spatial feature maps
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Fuse using Multi-Scale Attention
        fused = self.fusion(feat_a, feat_b)
        
        if is_probing: return fused
        return self.classifier(fused)

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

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