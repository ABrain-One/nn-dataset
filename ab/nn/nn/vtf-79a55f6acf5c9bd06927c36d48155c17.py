import torch
import torch.nn as nn
import torch.nn.functional as F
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
# New Architecture Components
# -------------------------------------------------

class MultiScaleGatedFusion(nn.Module):
    """
    Takes a list of feature maps from different scales, projects them to a common dimension,
    aligns spatially, applies a learned gating mechanism (soft attention over scales),
    and fuses them.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # 1. Project each scale to common out_dim
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Sequential(
                nn.Conv2d(dim, out_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_dim),
                nn.GELU()
            ))
        
        # 2. Learnable Gating (Attention) over scales
        # We compute a scalar weight for each scale based on the global average pooled features
        # This allows the network to dynamically decide which scales are most informative per batch/sample
        self.gate_proj = nn.Linear(out_dim * self.num_inputs, self.num_inputs)
        
        # 3. Fusion Head
        # After gating, we have (B, out_dim, H, W). 
        # We use a small MLP head for classification.
        self.head = nn.Sequential(
            nn.Linear(out_dim, 512),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(512, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        B = feature_maps[0].shape[0]
        # Use the smallest spatial dimension as the target for alignment (finest scale)
        # Actually, for CIFAR-10, the finest scale (largest H,W) contains the most detail.
        # Let's align all to the size of the first feature map (assuming it's the finest/first stage).
        target_H = feature_maps[0].shape[2]
        target_W = feature_maps[0].shape[3]
        
        projected_maps = []
        gate_features = []
        
        for i, fm in enumerate(feature_maps):
            # Resize to target spatial dimensions
            if fm.shape[2] != target_H or fm.shape[3] != target_W:
                fm = F.interpolate(fm, size=(target_H, target_W), mode='bilinear', align_corners=False)
            
            # Project
            proj = self.projectors[i](fm)
            projected_maps.append(proj)
            
            # Gather global features for gating
            # (B, out_dim, H, W) -> (B, out_dim)
            g_feat = F.adaptive_avg_pool2d(proj, 1).flatten(1)
            gate_features.append(g_feat)
        
        # Compute Gating Weights
        # Concatenate all global features: (B, out_dim * num_inputs)
        cat_feats = torch.cat(gate_features, dim=1)
        raw_gates = self.gate_proj(cat_feats) # (B, num_inputs)
        gates = F.softmax(raw_gates, dim=1) # (B, num_inputs)
        
        # Apply Gating
        # projected_maps is a list of (B, out_dim, H, W)
        # We want to compute sum(gate_i * map_i)
        # Stack to (B, num_inputs, out_dim, H, W)
        stacked = torch.stack(projected_maps, dim=1)
        
        # Reshape gates to (B, num_inputs, 1, 1, 1)
        gates_expanded = gates.unsqueeze(2).unsqueeze(3).unsqueeze(4)
        
        # Weighted sum
        fused = (stacked * gates_expanded).sum(dim=1) # (B, out_dim, H, W)
        
        # Pool and Classify
        pooled = F.adaptive_avg_pool2d(fused, 1).flatten(1) # (B, out_dim)
        
        return self.head(pooled)

# -------------------------------------------------
# Net (Multi-Scale Gated Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # Load EfficientNet B3
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1]) # Remove head
        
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
            
            # EfficientNet B3 structure indices for stage outputs
            # 0: Stem
            # 1-4: Stage 1
            # 5-8: Stage 2
            # 9-15: Stage 3
            # 16-22: Stage 4
            # 23: Final Conv
            # We take the output of the last block of each stage.
            # Stage 1 ends at index 4
            # Stage 2 ends at index 8
            # Stage 3 ends at index 15
            # Stage 4 ends at index 22
            target_indices = [4, 8, 15, 22]
            
            stage_features = []
            x = dummy
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            dims = [f.shape[1] for f in stage_features]
            
            # Common output dimension for fusion
            out_dim = 256
            
            self.fusion_head = MultiScaleGatedFusion(
                input_dims=dims,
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
        
        return self.fusion_head(stage_features)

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