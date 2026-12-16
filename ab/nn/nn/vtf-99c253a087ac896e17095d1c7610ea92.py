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
# New Architecture Components: Gated Multi-Scale Fusion
# -------------------------------------------------

class GatedStageFusion(nn.Module):
    """
    Takes a list of flattened features from different backbone stages.
    Projects them to a common dimension, applies learnable gating (softmax over stages),
    and outputs a fused vector. This allows the network to adaptively weight the contribution
    of each scale, which is more robust than fixed averaging or concatenation.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each stage to out_dim
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Linear(dim, out_dim, bias=False))
            
        # Gating mechanism: Learnable weights over stages
        # We use a small MLP to generate gates from the fused representation, or just learnable scalars?
        # Learnable scalars are safer and faster to converge. Let's use learnable scalars with softmax.
        self.gates = nn.Parameter(torch.zeros(self.num_inputs))
        
        # Fusion: Weighted sum of projected features
        # Then a final classification head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, features):
        """
        features: List of tensors, each (B, D_i)
        """
        projected = []
        for i, feat in enumerate(features):
            proj = self.projectors[i](feat)
            projected.append(proj)
            
        # Stack to (B, N, D)
        stacked = torch.stack(projected, dim=1)
        
        # Compute gates: softmax over the N dimension
        gate_weights = torch.softmax(self.gates, dim=0)  # (N,)
        gate_weights = gate_weights.view(1, -1, 1)  # (1, N, 1)
        
        # Weighted sum: (B, N, D) * (1, N, 1) -> (B, N, D) -> sum -> (B, D)
        fused = (stacked * gate_weights).sum(dim=1)
        
        return self.classifier(fused)

# -------------------------------------------------
# Net (Multi-Scale Gated Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbone ---
        # Use EfficientNet-B3. We will extract features from 4 distinct scales.
        # EfficientNet-B3 structure (torchvision):
        # 0: Conv2d (Stem)
        # 1-4: Stage 1 (MBConv)
        # 5-8: Stage 2 (MBConv)
        # 9-15: Stage 3 (MBConv)
        # 16-22: Stage 4 (MBConv)
        # 23: Conv2d (Final Projection)
        
        # We will capture:
        # 1. End of Stage 1 (Index 4)
        # 2. End of Stage 2 (Index 8)
        # 3. End of Stage 3 (Index 15)
        # 4. End of Stage 4 (Index 22)
        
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
            
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in target_indices:
                    # Pool to 1x1 to get vector
                    pooled = adaptive_pool_flatten(x)
                    stage_features.append(pooled)
            
            if not stage_features:
                stage_features = [adaptive_pool_flatten(x)]
            
            dims = [f.shape[1] for f in stage_features]
            
            # Build Gated Fusion Head
            out_dim = 512
            self.fusion_head = GatedStageFusion(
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
                # Pool to 1x1
                pooled = adaptive_pool_flatten(h)
                stage_features.append(pooled)
        
        if not stage_features:
            stage_features = [adaptive_pool_flatten(h)]
            
        if is_probing:
            return stage_features[-1]
        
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