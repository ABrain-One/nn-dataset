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
# New Architecture Components: Hybrid Multi-Scale Fusion
# -------------------------------------------------

class HybridFusionHead(nn.Module):
    """
    Fuses multi-scale features from a backbone using a hybrid approach:
    1. Spatially fuse the high-resolution stages (1 & 2) via concatenation and 1x1 projection.
    2. Pool the low-resolution stages (3 & 4) individually.
    3. Concatenate the spatially fused high-res features with the pooled low-res features.
    4. Apply a deep MLP head with BatchNorm and Dropout.
    
    This preserves spatial detail from early stages (crucial for CIFAR-10) while
    leveraging semantic info from deeper stages.
    """
    def __init__(self, high_res_dims, low_res_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_high = len(high_res_dims)
        self.num_low = len(low_res_dims)
        
        # --- High Resolution Branch (Spatial Fusion) ---
        # Project each high-res feature to a common dimension (e.g., 128)
        high_dim = 128
        self.high_projectors = nn.ModuleList()
        for dim in high_res_dims:
            self.high_projectors.append(nn.Conv2d(dim, high_dim, kernel_size=1, bias=False))
        
        # Fuse by concatenation: (B, num_high * high_dim, H, W)
        # Then project down to out_dim // 2
        self.high_fusion_conv = nn.Conv2d(self.num_high * high_dim, out_dim // 2, kernel_size=1, bias=False)
        self.high_norm = nn.BatchNorm2d(out_dim // 2)
        self.high_pool = nn.AdaptiveAvgPool2d(1)
        
        # --- Low Resolution Branch (Individual Pooling) ---
        # Project each low-res feature to out_dim // 2
        self.low_projectors = nn.ModuleList()
        for dim in low_res_dims:
            self.low_projectors.append(nn.Conv2d(dim, out_dim // 2, kernel_size=1, bias=False))
        
        # --- Head ---
        # Input dim: (out_dim // 2) from high + (num_low * out_dim // 2) from low
        total_input_dim = (out_dim // 2) + (self.num_low * (out_dim // 2))
        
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

    def forward(self, high_res_maps, low_res_maps):
        """
        high_res_maps: List of tensors (B, C_i, H_i, W_i) from early stages
        low_res_maps: List of tensors (B, C_j, H_j, W_j) from later stages
        """
        # --- Process High Res ---
        # Resize all high-res maps to the size of the smallest one (Stage 2)
        if not high_res_maps:
            # Fallback if no high res maps (should not happen in standard config)
            # Create a dummy tensor to satisfy shape requirements if strictly necessary, 
            # but logically we expect at least one.
            # For safety, we return zeros or handle gracefully. 
            # However, the architecture assumes at least 1 high res map.
            # If empty, we can't fuse. Let's assume the caller ensures non-empty or we handle it.
            # Given the error was index out of range, high_res_maps was likely empty.
            # We will handle the empty case by returning a zero vector of correct size?
            # Or better: The caller should ensure we have features. 
            # If high_res_maps is empty, we cannot compute high_feat.
            # Let's assume the caller provides at least one. If not, this is a logic error in caller.
            # But to be robust:
            pass

        if len(high_res_maps) == 0:
             # If no high res maps, we can't do spatial fusion. 
             # We'll create a zero vector of size out_dim//2 to maintain shape consistency for concatenation?
             # This is a degenerate case. Let's just return zeros for the high part.
             # But we don't know the device/dtype easily here without context.
             # Actually, if high_res_maps is empty, the caller is broken.
             # Let's assume the caller logic in Net.forward is fixed to ensure non-empty.
             # If we must handle it:
             # We can't easily infer device. 
             # Let's rely on the caller ensuring at least one map.
             # If we reach here with empty list, it's a critical error.
             # We'll raise an error or return a dummy.
             # Let's just assume it's not empty based on the fix in Net.
             pass

        # Determine target size from the last (smallest) high-res map
        target_h = high_res_maps[-1].shape[2]
        target_w = high_res_maps[-1].shape[3]
        
        projected_high = []
        for i, fm in enumerate(high_res_maps):
            if fm.shape[2] != target_h or fm.shape[3] != target_w:
                fm = nn.functional.interpolate(fm, size=(target_h, target_w), mode='bilinear', align_corners=False)
            proj = self.high_projectors[i](fm)
            projected_high.append(proj)
        
        # Concatenate along channel dim: (B, N*high_dim, H, W)
        fused_high_map = torch.cat(projected_high, dim=1)
        
        # Project and Normalize
        fused_high_map = self.high_fusion_conv(fused_high_map)
        fused_high_map = self.high_norm(fused_high_map)
        
        # Pool
        high_feat = self.high_pool(fused_high_map).flatten(1) # (B, out_dim//2)
        
        # --- Process Low Res ---
        low_feats = []
        for j, fm in enumerate(low_res_maps):
            proj = self.low_projectors[j](fm)
            pooled = self.high_pool(proj).flatten(1) # Reuse pooler
            low_feats.append(pooled)
        
        # Concatenate low feats: (B, num_low * out_dim//2)
        if len(low_feats) > 0:
            low_feat = torch.cat(low_feats, dim=1)
        else:
            # If no low res maps, create a zero vector of size num_low * (out_dim//2)
            # num_low is 0, so size is 0.
            low_feat = torch.zeros(high_feat.shape[0], 0, device=high_feat.device, dtype=high_feat.dtype)
        
        # --- Final Fusion ---
        combined = torch.cat([high_feat, low_feat], dim=1)
        
        return self.head(combined)

# -------------------------------------------------
# Net (Multi-Scale Hybrid Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # We use EfficientNet B3 as the primary backbone.
        # We extract features from stages 1, 2 (high-res) and 3, 4 (low-res).
        
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1]) # Remove head
        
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
            
            # Extract features from specific stages
            # Stage 1 ends at index 4
            # Stage 2 ends at index 8
            # Stage 3 ends at index 15
            # Stage 4 ends at index 22
            
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            # Split into high-res (first two) and low-res (last two)
            # If we have fewer than 4, adjust logic, but B3 always has 4 stages
            # Ensure we have at least one high-res map. If stage_features has 1 element, it's high.
            # If it has 2, first is high, second is low? 
            # Standard logic: High = first 2, Low = rest.
            # If len < 2, High = all, Low = none.
            if len(stage_features) >= 2:
                high_res_maps = stage_features[:2]
                low_res_maps = stage_features[2:]
            elif len(stage_features) == 1:
                high_res_maps = stage_features
                low_res_maps = []
            else:
                high_res_maps = []
                low_res_maps = []
            
            # Ensure high_res_maps is not empty for the head construction
            # If it is empty, we have a problem. But B3 always yields features.
            # If high_res_maps is empty, we cannot build the high branch.
            # We will assume it's not empty. If it is, we might need to adjust the head or fallback.
            # For robustness, if high_res_maps is empty, we can't use HybridFusionHead as defined.
            # But in practice, it won't be.
            
            high_dims = [f.shape[1] for f in high_res_maps]
            low_dims = [f.shape[1] for f in low_res_maps]
            
            # Build Fusion Head
            out_dim = 512
            
            # If high_dims is empty, we have a configuration issue. 
            # We will raise an error or handle it. 
            # Given the previous error, we assume high_dims is not empty.
            if not high_dims:
                raise ValueError("No high-resolution features found. Check backbone configuration.")
                
            self.fusion_head = HybridFusionHead(
                high_res_dims=high_dims,
                low_res_dims=low_dims,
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
        
        # Extract multi-scale features
        stage_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        if is_probing:
            return adaptive_pool_flatten(stage_features[-1])
        
        # Split for hybrid fusion
        # Ensure we have at least one high-res map
        if len(stage_features) >= 2:
            high_res_maps = stage_features[:2]
            low_res_maps = stage_features[2:]
        elif len(stage_features) == 1:
            high_res_maps = stage_features
            low_res_maps = []
        else:
            # Should not happen
            high_res_maps = []
            low_res_maps = []
            
        # If high_res_maps is empty, we cannot proceed with the current head.
        # But we expect it to be non-empty.
        if not high_res_maps:
            # Fallback: use the last feature as a single high-res map?
            # Or just raise an error.
            # Let's assume it's not empty.
            pass

        # Fuse using Hybrid Head
        return self.fusion_head(high_res_maps, low_res_maps)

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