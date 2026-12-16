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
# New Architecture Components: Dual-Backbone Multi-Scale Fusion with Gating
# -------------------------------------------------

class SEAttention(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.GELU(),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class GatedDualBackboneFusion(nn.Module):
    """
    Takes features from EfficientNet B3 (multi-scale) and RegNet-Y-400MF (global).
    1. Projects EfficientNet stages to a common dimension.
    2. Applies SE attention to each stage.
    3. Projects RegNet features to the same dimension.
    4. Learns a gating mechanism (softmax over all inputs) to weight the features.
    5. Fuses via weighted sum and classifies.
    """
    def __init__(self, eff_dims, reg_dim, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_eff = len(eff_dims)
        self.num_total = self.num_eff + 1  # +1 for RegNet
        
        # Projectors for EfficientNet stages
        self.eff_projectors = nn.ModuleList()
        self.eff_attentions = nn.ModuleList()
        for dim in eff_dims:
            self.eff_projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            self.eff_attentions.append(SEAttention(out_dim, reduction=8))
        
        # Projector for RegNet
        self.reg_projector = nn.Conv2d(reg_dim, out_dim, kernel_size=1, bias=False)
        self.reg_attention = SEAttention(out_dim, reduction=8)
        
        # Gating: Learnable parameters for initial weights, but we compute dynamic gates
        # from the pooled features to allow input-dependent weighting.
        # Input to gate: concat of all pooled features (B, num_total * out_dim)
        # Output: (B, num_total)
        self.gate_mlp = nn.Sequential(
            nn.Linear(out_dim * self.num_total, out_dim * self.num_total // 4),
            nn.GELU(),
            nn.Linear(out_dim * self.num_total // 4, self.num_total),
            nn.Softmax(dim=1)
        )
        
        # Classification Head
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.BatchNorm1d(out_dim // 2),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, eff_maps, reg_map):
        """
        eff_maps: List of (B, C_i, H_i, W_i) from EfficientNet stages.
        reg_map: (B, C_r, H_r, W_r) from RegNet.
        """
        B = eff_maps[0].shape[0]
        
        # Target spatial size: Use the largest map from EfficientNet to preserve detail
        max_h = max(m.shape[2] for m in eff_maps)
        max_w = max(m.shape[3] for m in eff_maps)
        
        processed_maps = []
        pooled_maps = []
        
        # Process EfficientNet stages
        for i, fm in enumerate(eff_maps):
            # Resize to common spatial dimensions
            if fm.shape[2] != max_h or fm.shape[3] != max_w:
                fm = nn.functional.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
            
            proj = self.eff_projectors[i](fm)
            attended = self.eff_attentions[i](proj)
            
            processed_maps.append(attended)
            pooled_maps.append(attended.mean(dim=[2, 3]))
        
        # Process RegNet
        if reg_map.shape[2] != max_h or reg_map.shape[3] != max_w:
            reg_map = nn.functional.interpolate(reg_map, size=(max_h, max_w), mode='bilinear', align_corners=False)
        
        reg_proj = self.reg_projector(reg_map)
        reg_attended = self.reg_attention(reg_proj)
        
        processed_maps.append(reg_attended)
        pooled_maps.append(reg_attended.mean(dim=[2, 3]))
        
        # Compute Gating Weights
        gate_input = torch.cat(pooled_maps, dim=1) # (B, num_total * out_dim)
        gates = self.gate_mlp(gate_input) # (B, num_total)
        
        # Weighted Sum
        # Stack processed maps: (num_total, B, C, H, W)
        stacked_maps = torch.stack(processed_maps, dim=0)
        # Reshape gates: (B, num_total, 1, 1, 1)
        gate_weights = gates.view(B, self.num_total, 1, 1, 1)
        
        # Transpose to align dimensions for broadcasting: (num_total, B, C, H, W)
        stacked_maps_t = stacked_maps.transpose(0, 1)
        
        fused = (stacked_maps_t * gate_weights).sum(dim=1) # (B, C, H, W)
        
        # Pool and Classify
        pooled_final = fused.mean(dim=[2, 3]) # (B, C)
        
        return self.head(pooled_final)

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
        # EfficientNet B3 for multi-scale features
        self.backbone_eff = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_eff = nn.Sequential(*list(self.backbone_eff.children())[:-1])
        
        # RegNet-Y-400MF for complementary global features
        self.backbone_reg = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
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
            
            # Extract EfficientNet stages
            # Indices: 4 (End Stage 1), 8 (End Stage 2), 15 (End Stage 3), 22 (End Stage 4)
            eff_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_eff):
                x = layer(x)
                if i in target_indices:
                    eff_features.append(x)
            
            if not eff_features:
                eff_features = [x]
            
            eff_dims = [f.shape[1] for f in eff_features]
            
            # Extract RegNet features
            reg_feat = self.backbone_reg(dummy)
            if reg_feat.dim() == 4:
                reg_dim = reg_feat.shape[1]
            else:
                # If it's flattened, reshape to 1x1
                reg_feat = reg_feat.view(1, -1, 1, 1)
                reg_dim = reg_feat.shape[1]
            
            # Build Fusion Head
            out_dim = 256
            
            self.fusion_head = GatedDualBackboneFusion(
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
        
        # Extract EfficientNet stages
        eff_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_eff):
            h = layer(h)
            if i in target_indices:
                eff_features.append(h)
        
        if not eff_features:
            eff_features = [h]
            
        # Extract RegNet features
        reg_feat = self.backbone_reg(x)
        if reg_feat.dim() == 4:
            pass
        else:
            b, c = reg_feat.shape
            reg_feat = reg_feat.view(b, c, 1, 1)
            
        if is_probing:
            # Return a dummy tensor for probing if needed
            return adaptive_pool_flatten(eff_features[-1])
        
        # Fuse using Gated Dual-Backbone Head
        return self.fusion_head(eff_features, reg_feat)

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