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
# New Architecture Components: Dual-Backbone Gated Fusion
# -------------------------------------------------

class DualGatedFusion(nn.Module):
    """
    Fuses features from two backbones (EfficientNet-B3 and ConvNeXt-Tiny) 
    across multiple scales using a learned gating mechanism.
    """
    def __init__(self, dims_list, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(dims_list)
        self.input_dims = dims_list
        
        # Project each input feature to a common dimension
        self.projectors = nn.ModuleList()
        for dim in dims_list:
            self.projectors.append(nn.Sequential(
                nn.Linear(dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU()
            ))
        
        # Gating Network: Takes the concatenation of projected features
        # and outputs a weight for each input
        self.gate = nn.Sequential(
            nn.Linear(out_dim * self.num_inputs, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, self.num_inputs),
            nn.Softmax(dim=1)
        )
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.BatchNorm1d(out_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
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
# Net (Dual-Backbone Multi-Scale Gated Fusion Architecture)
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
        
        # We use ConvNeXt-Tiny as the secondary backbone.
        # We extract features from stages 1, 2, 3, 4.
        self.backbone_b = torchvision.models.convnext_tiny(weights="DEFAULT")
        # ConvNeXt structure:
        # self.features is a Sequential containing:
        # 0: Stem (Conv + LayerNorm + GELU)
        # 1: Stage 1 (Sequential of Blocks)
        # 2: Stage 2 (Sequential of Blocks)
        # 3: Stage 3 (Sequential of Blocks)
        # 4: Stage 4 (Sequential of Blocks)
        # 5: LayerNorm
        # 6: Head
        # We want the output of each stage.
        # So we keep features[0:5] (Stem + 4 Stages)
        self.backbone_b = nn.Sequential(*list(self.backbone_b.features.children())[:5])
        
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
            
            # Extract features from specific stages of ConvNeXt-Tiny
            # Indices: 0 (Stem), 1 (Stage 1), 2 (Stage 2), 3 (Stage 3), 4 (Stage 4)
            # We want the output of the stages.
            # Stem is index 0. Stage 1 is index 1. Stage 2 is index 2. Stage 3 is index 3. Stage 4 is index 4.
            stage_features_b = []
            x = dummy
            target_indices_b = [0, 1, 2, 3, 4]
            
            for i, layer in enumerate(self.backbone_b):
                x = layer(x)
                if i in target_indices_b:
                    stage_features_b.append(x)
            
            if not stage_features_b:
                stage_features_b = [x]
            
            # Pool each stage feature to 1D vector
            pooled_features = []
            for f in stage_features_a:
                pooled_features.append(adaptive_pool_flatten(f))
            for f in stage_features_b:
                pooled_features.append(adaptive_pool_flatten(f))
            
            dims = [f.shape[1] for f in pooled_features]
            
            # Build Fusion Head
            # Common output dimension for the fusion
            out_dim = 512
            
            self.fusion_head = DualGatedFusion(
                dims_list=dims,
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
        
        # Extract multi-scale features from Backbone A (EfficientNet)
        stage_features_a = []
        h = x
        target_indices_a = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices_a:
                stage_features_a.append(h)
        
        if not stage_features_a:
            stage_features_a = [h]
            
        # Extract multi-scale features from Backbone B (ConvNeXt)
        stage_features_b = []
        h = x
        target_indices_b = [0, 1, 2, 3, 4]
        
        for i, layer in enumerate(self.backbone_b):
            h = layer(h)
            if i in target_indices_b:
                stage_features_b.append(h)
        
        if not stage_features_b:
            stage_features_b = [h]
            
        if is_probing:
            return adaptive_pool_flatten(stage_features_a[-1])
        
        # Pool each stage feature
        pooled_features = []
        for f in stage_features_a:
            pooled_features.append(adaptive_pool_flatten(f))
        for f in stage_features_b:
            pooled_features.append(adaptive_pool_flatten(f))
        
        # Fuse using Gated Fusion
        return self.fusion_head(pooled_features)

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