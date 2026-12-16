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
    return x.flatten(1) if x.ndim > 4 else x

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
# New Architecture Components: Dual-Backbone Multi-Scale Gated Fusion
# -------------------------------------------------

class ChannelAttention(nn.Module):
    """
    SE-style channel attention.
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
        b, c, h, w = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class DualGatedFusion(nn.Module):
    """
    Takes features from two backbones (EfficientNet B3 and RegNetY-400MF).
    For each backbone, it extracts multi-scale features (stages 1-4).
    It projects them to a common dimension, applies channel attention,
    and fuses them using a learned gating mechanism that combines
    the multi-scale features of both backbones.
    """
    def __init__(self, dims_eff, dims_reg, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.out_dim = out_dim
        self.num_eff = len(dims_eff)
        self.num_reg = len(dims_reg)
        
        # Projectors for EfficientNet stages
        self.proj_eff = nn.ModuleList()
        self.attn_eff = nn.ModuleList()
        for dim in dims_eff:
            self.proj_eff.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            self.attn_eff.append(ChannelAttention(out_dim))
            
        # Projectors for RegNet stages
        self.proj_reg = nn.ModuleList()
        self.attn_reg = nn.ModuleList()
        for dim in dims_reg:
            self.proj_reg.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            self.attn_reg.append(ChannelAttention(out_dim))
            
        # Gating mechanism
        # We compute a global descriptor for each backbone's fused features
        # and use a small MLP to generate gates for each stage of each backbone.
        # To keep it simple and effective for 1-epoch training, we use learnable gates
        # initialized to uniform, but modulated by the global feature statistics.
        
        # Global descriptors: (B, out_dim) for each backbone
        # We'll create a simple gate network that takes the concatenated global features
        # and outputs weights for all stages (num_eff + num_reg).
        
        total_stages = self.num_eff + self.num_reg
        self.gate_net = nn.Sequential(
            nn.Linear(out_dim * 2, total_stages),
            nn.Softmax(dim=1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.BatchNorm1d(out_dim // 2),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, eff_features, reg_features):
        """
        eff_features: List of tensors from EfficientNet stages
        reg_features: List of tensors from RegNet stages
        """
        B = eff_features[0].shape[0]
        
        # Target spatial size: use the largest spatial dimension from the first backbone's first feature
        # EfficientNet stage 1 is 56x56 (for 224 input), RegNet stage 1 is 56x56.
        # We align all to the size of the first feature of the first backbone.
        target_h = eff_features[0].shape[2]
        target_w = eff_features[0].shape[3]
        
        processed_maps = []
        global_descriptors = []
        
        # Process EfficientNet features
        eff_pooled = []
        for i, fm in enumerate(eff_features):
            if fm.shape[2] != target_h or fm.shape[3] != target_w:
                fm = nn.functional.interpolate(fm, size=(target_h, target_w), mode='bilinear', align_corners=False)
            proj = self.proj_eff[i](fm)
            attended = self.attn_eff[i](proj)
            processed_maps.append(attended)
            eff_pooled.append(attended.mean(dim=[2, 3]))
            
        eff_global = torch.stack(eff_pooled, dim=1).mean(dim=1) # (B, out_dim)
        
        # Process RegNet features
        reg_pooled = []
        for i, fm in enumerate(reg_features):
            if fm.shape[2] != target_h or fm.shape[3] != target_w:
                fm = nn.functional.interpolate(fm, size=(target_h, target_w), mode='bilinear', align_corners=False)
            proj = self.proj_reg[i](fm)
            attended = self.attn_reg[i](proj)
            processed_maps.append(attended)
            reg_pooled.append(attended.mean(dim=[2, 3]))
            
        reg_global = torch.stack(reg_pooled, dim=1).mean(dim=1) # (B, out_dim)
        
        # Compute gates
        gate_input = torch.cat([eff_global, reg_global], dim=1) # (B, 2*out_dim)
        gates = self.gate_net(gate_input) # (B, total_stages)
        
        # Weighted sum of all processed maps
        # We need to stack the maps to apply the gates
        # processed_maps is a list of (B, out_dim, H, W)
        # We sum them with weights
        # Reshape gates: (B, total_stages) -> (B, total_stages, 1, 1, 1)
        gates = gates.unsqueeze(1).unsqueeze(2).unsqueeze(3)
        
        stacked_maps = torch.stack(processed_maps, dim=1) # (B, total_stages, out_dim, H, W)
        fused = (stacked_maps * gates).sum(dim=1) # (B, out_dim, H, W)
        
        # Pool and classify
        pooled = nn.functional.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        return self.classifier(pooled)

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
        # EfficientNet B3
        self.backbone_eff = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_eff = nn.Sequential(*list(self.backbone_eff.children())[:-1])
        
        # RegNetY-400MF
        self.backbone_reg = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        self.backbone_reg = nn.Sequential(*list(self.backbone_reg.children())[:-1])
        
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            if len(in_shape) == 4:
                C, H, W = in_shape[1], in_shape[2], in_shape[3]
            elif len(in_shape) == 3:
                C, H, W = in_shape[0], in_shape[1], in_shape[2]
            else:
                C, H, W = 3, 224, 224
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Extract EfficientNet features
            eff_features = []
            x = dummy
            # EfficientNet B3 indices: 4, 8, 15, 22
            for i, layer in enumerate(self.backbone_eff):
                x = layer(x)
                if i in [4, 8, 15, 22]:
                    eff_features.append(x)
            
            # Extract RegNet features
            reg_features = []
            x = dummy
            # RegNetY-400MF structure:
            # Stem, then stages.
            # We need to identify stage boundaries.
            # RegNetY-400MF has 4 stages.
            # Let's probe spatial size changes.
            prev_spatial = None
            for i, layer in enumerate(self.backbone_reg):
                x = layer(x)
                curr_spatial = (x.shape[2], x.shape[3])
                if prev_spatial is not None and curr_spatial != prev_spatial:
                    # Stage boundary
                    reg_features.append(x)
                prev_spatial = curr_spatial
            
            # If we didn't capture enough, just take the last one
            if len(reg_features) < 4:
                # Fallback: just take the final output
                if not reg_features:
                    reg_features = [x]
            
            # Ensure we have at least one feature for each
            if not eff_features:
                eff_features = [x]
            
            dims_eff = [f.shape[1] for f in eff_features]
            dims_reg = [f.shape[1] for f in reg_features]
            
            # Build Fusion Head
            out_dim = 256
            
            self.fusion_head = DualGatedFusion(
                dims_eff=dims_eff,
                dims_reg=dims_reg,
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
        
        # Extract EfficientNet features
        eff_features = []
        h = x
        for i, layer in enumerate(self.backbone_eff):
            h = layer(h)
            if i in [4, 8, 15, 22]:
                eff_features.append(h)
        
        # Extract RegNet features
        reg_features = []
        h = x
        prev_spatial = None
        for i, layer in enumerate(self.backbone_reg):
            h = layer(h)
            curr_spatial = (h.shape[2], h.shape[3])
            if prev_spatial is not None and curr_spatial != prev_spatial:
                reg_features.append(h)
            prev_spatial = curr_spatial
        
        if not eff_features:
            eff_features = [h]
        if not reg_features:
            reg_features = [h]
            
        if is_probing:
            return adaptive_pool_flatten(eff_features[-1])
        
        # Fuse using Dual Gated Fusion
        return self.fusion_head(eff_features, reg_features)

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