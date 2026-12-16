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
# New Architecture Components: Gated Multi-Scale Fusion with Second Backbone
# -------------------------------------------------

class GatedFusionHead(nn.Module):
    """
    Takes a list of flattened feature vectors from different sources (stages/backbones),
    projects them to a common dimension, applies a gating mechanism to weight their importance,
    and fuses them into a final classification vector.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input vector to a common dimension
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Sequential(
                nn.Linear(dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU(),
                nn.Dropout(p=dropout_prob)
            ))
        
        # Gating mechanism: learns a weight for each source
        self.gate = nn.Sequential(
            nn.Linear(out_dim * self.num_inputs, self.num_inputs),
            nn.Softmax(dim=-1)
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.BatchNorm1d(out_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, features):
        """
        features: List of tensors, each (B, D_i)
        """
        B = features[0].shape[0]
        
        projected = []
        for i, feat in enumerate(features):
            proj = self.projectors[i](feat)
            projected.append(proj)
        
        # Stack for gating: (B, num_inputs, out_dim)
        stacked = torch.stack(projected, dim=1)
        
        # Generate gates: (B, num_inputs)
        gate_input = stacked.flatten(1) # (B, num_inputs * out_dim)
        weights = self.gate(gate_input) # (B, num_inputs)
        
        # Weighted sum
        fused = torch.einsum('bi,bid->bd', weights, stacked) # (B, out_dim)
        
        return self.classifier(fused)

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

        # --- Backbones ---
        # Primary: EfficientNet B3 (multi-stage)
        # Secondary: RegNet Y 400MF (global features)
        
        # We load EfficientNet B3 and unwrap it to access stages.
        # We load RegNet Y 400MF and unwrap it to get global features.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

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
            
            # 1. Extract EfficientNet B3 stage features
            # EfficientNet B3 structure in torchvision:
            # 0: Conv2d (Stem)
            # 1-4: MBConv (Stage 1)
            # 5-8: MBConv (Stage 2)
            # 9-15: MBConv (Stage 3)
            # 16-22: MBConv (Stage 4)
            # 23: Conv2d (Final projection)
            
            # We capture features at the end of stages 1, 2, 3, and 4 (indices 4, 8, 15, 22).
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_a.m):
                x = layer(x)
                if i in target_indices:
                    # Pool each stage to a global vector
                    pooled = adaptive_pool_flatten(x)
                    stage_features.append(pooled)
            
            # 2. Extract RegNet Y 400MF features
            # RegNet Y 400MF outputs a single feature map at the end of the backbone.
            regnet_out = self.backbone_b(dummy)
            regnet_feat = adaptive_pool_flatten(regnet_out)
            stage_features.append(regnet_feat)
            
            # Get dimensions
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Common output dimension for the fusion
            out_dim = 256
            
            self.fusion_head = GatedFusionHead(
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
        
        # 1. Extract EfficientNet B3 multi-scale features
        stage_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_a.m):
            h = layer(h)
            if i in target_indices:
                pooled = adaptive_pool_flatten(h)
                stage_features.append(pooled)
        
        # 2. Extract RegNet Y 400MF features
        regnet_out = self.backbone_b(x)
        regnet_feat = adaptive_pool_flatten(regnet_out)
        stage_features.append(regnet_feat)
        
        if is_probing:
            # Return a dummy tensor for probing if needed
            # Concatenate all features for dimension checking
            return torch.cat(stage_features, dim=1)
        
        # Fuse using Gated Head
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