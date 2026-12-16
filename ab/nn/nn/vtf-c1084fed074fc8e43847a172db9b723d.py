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
# New Architecture Components: Hybrid Dual-Backbone Fusion
# -------------------------------------------------

class HybridDualFusion(nn.Module):
    """
    Fuses features from EfficientNet-B3 (multi-scale) and RegNet-Y-400MF (single scale).
    1. EfficientNet: Uses Spatial Attention + Averaging for its 4 stages (Pyramid style).
    2. RegNet: Uses Channel Attention (SE-like) + Global Pooling.
    3. Combines the two fused vectors via Concatenation.
    4. Applies a deep MLP head with BatchNorm and Dropout.
    """
    def __init__(self, eff_dims, reg_dim, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_eff = len(eff_dims)
        
        # --- EfficientNet Branch (Spatial Pyramid) ---
        # Project each stage to out_dim
        self.eff_projectors = nn.ModuleList()
        self.eff_attentions = nn.ModuleList()
        
        for dim in eff_dims:
            self.eff_projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            # Spatial Attention (SE-like but applied spatially via 1x1 convs)
            self.eff_attentions.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(out_dim, out_dim // 4),
                nn.GELU(),
                nn.Linear(out_dim // 4, out_dim),
                nn.Sigmoid(),
                nn.Unflatten(1, (out_dim, 1, 1))
            ))
        
        self.eff_pool = nn.AdaptiveAvgPool2d(1)
        
        # --- RegNet Branch (Channel Attention) ---
        # Project RegNet features to out_dim
        self.reg_projector = nn.Conv2d(reg_dim, out_dim, kernel_size=1, bias=False)
        # Channel Attention (SE Block)
        self.reg_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_dim, out_dim // 8),
            nn.GELU(),
            nn.Linear(out_dim // 8, out_dim),
            nn.Sigmoid(),
            nn.Unflatten(1, (out_dim, 1, 1))
        )
        self.reg_pool = nn.AdaptiveAvgPool2d(1)
        
        # --- Head ---
        # Input: out_dim (Eff) + out_dim (Reg)
        total_input_dim = out_dim * 2
        
        self.head = nn.Sequential(
            nn.Linear(total_input_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.BatchNorm1d(out_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, eff_maps, reg_map):
        """
        eff_maps: List of 4 tensors (B, C_i, H_i, W_i)
        reg_map: Tensor (B, C_reg, H_reg, W_reg)
        """
        # --- Process EfficientNet ---
        # Target size: size of the smallest map (Stage 4)
        target_h = eff_maps[-1].shape[2]
        target_w = eff_maps[-1].shape[3]
        
        eff_fused_maps = []
        for i, fm in enumerate(eff_maps):
            if fm.shape[2] != target_h or fm.shape[3] != target_w:
                fm = nn.functional.interpolate(fm, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
            proj = self.eff_projectors[i](fm)
            # Apply attention (broadcasts to spatial dims)
            attn = self.eff_attentions[i](proj)
            attended = proj * attn
            eff_fused_maps.append(attended)
        
        # Average the attended maps
        eff_fused = torch.stack(eff_fused_maps, dim=0).mean(dim=0)
        eff_feat = self.eff_pool(eff_fused).flatten(1)
        
        # --- Process RegNet ---
        reg_proj = self.reg_projector(reg_map)
        reg_attn = self.reg_se(reg_proj)
        reg_attended = reg_proj * reg_attn
        reg_feat = self.reg_pool(reg_attended).flatten(1)
        
        # --- Combine ---
        combined = torch.cat([eff_feat, reg_feat], dim=1)
        
        return self.head(combined)

# -------------------------------------------------
# Net (Dual-Backbone Multi-Scale Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # EfficientNet B3 (Primary, Multi-Scale)
        self.backbone_eff = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_eff = nn.Sequential(*list(self.backbone_eff.children())[:-1])
        
        # RegNet Y 400MF (Secondary, Single Scale)
        self.backbone_reg = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        self.backbone_reg = nn.Sequential(*list(self.backbone_reg.children())[:-1])
        
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            # Determine input channels and size
            if len(in_shape) == 4:
                C, H, W = in_shape[1], in_shape[2], in_shape[3]
            elif len(in_shape) == 3:
                C, H, W = in_shape[0], in_shape[1], in_shape[2]
            else:
                C, H, W = 3, 224, 224
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Extract EfficientNet features
            eff_stage_features = []
            x_eff = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_eff):
                x_eff = layer(x_eff)
                if i in target_indices:
                    eff_stage_features.append(x_eff)
            
            if not eff_stage_features:
                eff_stage_features = [x_eff]
            
            eff_dims = [f.shape[1] for f in eff_stage_features]
            
            # Extract RegNet features
            x_reg = self.backbone_reg(dummy)
            reg_dim = x_reg.shape[1]
            
            # Build Fusion Head
            out_dim = 256
            
            self.fusion_head = HybridDualFusion(
                eff_dims=eff_dims,
                reg_dim=reg_dim,
                out_dim=out_dim,
                num_classes=num_classes,
                dropout_prob=dropout_prob
            )
            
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
        
        # Extract EfficientNet multi-scale features
        eff_stage_features = []
        h_eff = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_eff):
            h_eff = layer(h_eff)
            if i in target_indices:
                eff_stage_features.append(h_eff)
        
        if not eff_stage_features:
            eff_stage_features = [h_eff]
            
        # Extract RegNet features
        h_reg = self.backbone_reg(x)
        
        if is_probing:
            # Return a dummy tensor for probing
            # We need to return something with the correct shape if probing is used for dimension inference elsewhere,
            # but here we build the head in init, so probing is mostly for safety or external checks.
            # We return the pooled RegNet feature as a placeholder 1D vector.
            return adaptive_pool_flatten(h_reg)
        
        # Fuse using Hybrid Dual Head
        return self.fusion_head(eff_stage_features, h_reg)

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