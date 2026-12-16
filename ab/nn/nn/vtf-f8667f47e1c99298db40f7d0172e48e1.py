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
# New Architecture Components: Cross-Backbone Gated Fusion
# -------------------------------------------------

class CrossBackboneGatedFusion(nn.Module):
    """
    Fuses features from multiple backbones (EfficientNet-B3 stages + MobileNetV2 stages).
    Uses learnable gating to weight the importance of each feature stream.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature to a common dimension
        self.projectors = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for dim in input_dims:
            self.projectors.append(nn.Sequential(
                nn.Linear(dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU()
            ))
            self.norms.append(nn.Identity()) # Placeholder, BatchNorm is in projector
        
        # Gating Network: Takes the concatenation of projected features
        # and outputs a weight for each input
        # We use a small MLP to generate gates
        self.gate = nn.Sequential(
            nn.Linear(out_dim * self.num_inputs, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, self.num_inputs),
            nn.Softmax(dim=1)
        )
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_vectors):
        """
        feature_vectors: List of tensors, each (B, D_i)
        """
        projected = []
        for i, fv in enumerate(feature_vectors):
            projected.append(self.projectors[i](fv))
        
        # Concatenate all projected features for gating
        concat_proj = torch.cat(projected, dim=1)
        
        # Generate gates
        gates = self.gate(concat_proj) # (B, num_inputs)
        
        # Weighted sum
        # Reshape gates to (B, num_inputs, 1)
        gates = gates.unsqueeze(2)
        
        # Stack projected features to (B, num_inputs, out_dim)
        stacked = torch.stack(projected, dim=1)
        
        # Weighted sum
        fused = (stacked * gates).sum(dim=1) # (B, out_dim)
        
        return self.classifier(fused)

# -------------------------------------------------
# Net (Multi-Backbone Multi-Scale Architecture)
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
        # We extract features from stages 1, 2, 3, 4.
        
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1]) # Remove head
        
        # We use MobileNetV2 as a secondary backbone for diversity.
        # We extract features from its stages.
        self.backbone_b = torchvision.models.mobilenet_v2(weights="DEFAULT")
        self.backbone_b = nn.Sequential(*list(self.backbone_b.children())[:-1]) # Remove head
        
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
            
            # Extract features from specific stages of EfficientNet B3
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            stage_features_a = []
            x = dummy
            target_indices_a = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices_a:
                    stage_features_a.append(x)
            
            if not stage_features_a:
                stage_features_a = [x]
            
            # Extract features from MobileNetV2
            # MobileNetV2 structure:
            # 0: Conv2d (Stem)
            # 1-8: Inverted Residuals
            # 9: Conv2d (Final projection)
            # Let's take the output of the last few blocks and the final conv.
            # Indices: 4, 6, 8, 9 (approximate stage ends)
            # Actually, let's just take the final output of the truncated backbone (which is the 1x1 conv before head)
            # And maybe one intermediate.
            # MobileNetV2 features:
            # 0: Conv
            # 1-8: Blocks
            # 9: Conv
            # Let's take index 8 (end of block 8) and 9 (final conv).
            stage_features_b = []
            x = dummy
            target_indices_b = [8, 9] # End of last block, and final conv
            
            for i, layer in enumerate(self.backbone_b):
                x = layer(x)
                if i in target_indices_b:
                    stage_features_b.append(x)
            
            if not stage_features_b:
                stage_features_b = [x]
            
            # Pool each stage feature to 1D vector
            pooled_a = [adaptive_pool_flatten(f) for f in stage_features_a]
            pooled_b = [adaptive_pool_flatten(f) for f in stage_features_b]
            
            all_features = pooled_a + pooled_b
            dims = [f.shape[1] for f in all_features]
            
            # Build Fusion Head
            # Common output dimension for the fusion
            out_dim = 512
            
            self.fusion_head = CrossBackboneGatedFusion(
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
        
        # Extract features from EfficientNet B3
        stage_features_a = []
        h = x
        target_indices_a = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices_a:
                stage_features_a.append(h)
        
        if not stage_features_a:
            stage_features_a = [h]
            
        # Extract features from MobileNetV2
        stage_features_b = []
        h = x
        target_indices_b = [8, 9]
        
        for i, layer in enumerate(self.backbone_b):
            h = layer(h)
            if i in target_indices_b:
                stage_features_b.append(h)
        
        if not stage_features_b:
            stage_features_b = [h]
            
        if is_probing:
            # Return a dummy tensor for probing
            return adaptive_pool_flatten(stage_features_a[-1])
        
        # Pool each stage feature
        pooled_a = [adaptive_pool_flatten(f) for f in stage_features_a]
        pooled_b = [adaptive_pool_flatten(f) for f in stage_features_b]
        
        all_features = pooled_a + pooled_b
        
        # Fuse using Gated Fusion
        return self.fusion_head(all_features)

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