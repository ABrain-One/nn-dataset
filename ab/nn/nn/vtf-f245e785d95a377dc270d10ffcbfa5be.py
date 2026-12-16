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
# New Architecture Components: Gated Multi-Scale Cross-Backbone Fusion
# -------------------------------------------------

class GatedFeatureFusion(nn.Module):
    """
    Fuses features from multiple backbones using a gating mechanism.
    This allows the network to dynamically weigh the contribution of each backbone
    based on the input, which is more flexible than simple concatenation.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        
        # Project each input to a common dimension
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Sequential(
                nn.Linear(dim, out_dim),
                nn.GELU(),
                nn.Dropout(dropout_prob)
            ))
        
        # Gating network: takes the concatenated projected features and produces weights
        # We use a simple MLP to generate weights for each input
        self.gate_mlp = nn.Sequential(
            nn.Linear(out_dim * self.num_inputs, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, self.num_inputs),
            nn.Softmax(dim=-1)
        )
        
        # Final classifier
        self.classifier = nn.Linear(out_dim, num_classes)

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, D_i)
        """
        B = features_list[0].shape[0]
        
        # Project all features to common dimension
        projected = [self.projectors[i](features_list[i]) for i in range(self.num_inputs)]
        # projected: List of (B, out_dim)
        
        # Concatenate for gating
        concat = torch.cat(projected, dim=1)  # (B, out_dim * num_inputs)
        
        # Generate gate weights
        gates = self.gate_mlp(concat)  # (B, num_inputs)
        
        # Apply gates: weighted sum of projected features
        # Reshape gates to (B, num_inputs, 1)
        gates = gates.unsqueeze(-1)  # (B, num_inputs, 1)
        
        # Stack projected features to (B, num_inputs, out_dim)
        stacked = torch.stack(projected, dim=1)  # (B, num_inputs, out_dim)
        
        # Weighted sum
        fused = (gates * stacked).sum(dim=1)  # (B, out_dim)
        
        return self.classifier(fused)

# -------------------------------------------------
# Net (Gated Multi-Scale Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # We use 3 backbones from different families to capture diverse features:
        # 1. EfficientNet B3 (Strong semantic, heavy)
        # 2. RegNet Y 400MF (Different family, efficient)
        # 3. MobileNetV2 (Lightweight, different receptive fields)
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)

        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe dimensions
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            f_c = adaptive_pool_flatten(self.backbone_c(dummy))
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            dim_c = f_c.shape[1]
            
            # Build Gated Fusion Head
            # Common output dimension for the fusion
            out_dim = 512
            
            self.fusion_head = GatedFeatureFusion(
                input_dims=[dim_a, dim_b, dim_c],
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
        
        # Extract features
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        if is_probing:
            return torch.cat([f_a, f_b, f_c], dim=1)
        
        # Fuse using Gated Head
        return self.fusion_head([f_a, f_b, f_c])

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