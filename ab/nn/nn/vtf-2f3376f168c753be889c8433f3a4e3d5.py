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
# New Architecture Components: Dual-Backbone Cross-Attention Fusion
# -------------------------------------------------

class DualBackboneCrossAttentionFusion(nn.Module):
    """
    Fuses multi-scale features from two different backbones (EfficientNet-B3 and RegNet-Y-400MF).
    Uses Cross-Attention to allow the features from one backbone to query the other,
    capturing complementary information that simple concatenation might miss.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature to a common dimension
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Sequential(
                nn.Linear(dim, out_dim),
                nn.GELU()
            ))
        
        # Cross-Attention Mechanism
        # We treat the projected features from different backbones as 'Queries' and 'Keys/Values'
        # To keep it simple and efficient, we use a single-head cross-attention layer.
        self.cross_attn = nn.MultiheadAttention(embed_dim=out_dim, num_heads=4, dropout=dropout_prob, batch_first=True)
        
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
        
        # Stack to (B, N, D) where N is number of backbones/stages
        stacked = torch.stack(projected, dim=1) # (B, N, D)
        
        # Cross Attention: Q=K=V=stacked
        # This allows each feature vector to attend to all others, effectively fusing them.
        attn_out, _ = self.cross_attn(stacked, stacked, stacked)
        
        # Global Average Pooling over the sequence dimension
        fused = attn_out.mean(dim=1) # (B, D)
        
        return self.classifier(fused)

# -------------------------------------------------
# Net (Dual-Backbone Multi-Scale Cross-Attention Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # 1. EfficientNet-B3: Strong hierarchical features.
        self.backbone_eff = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_eff = nn.Sequential(*list(self.backbone_eff.children())[:-1]) # Remove head
        
        # 2. RegNet-Y-400MF: Different inductive bias, good for small objects.
        self.backbone_regnet = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        # RegNet-Y-400MF output is a 4D tensor (B, C, H, W) from the features module.
        # We will pool it to 1D for the fusion head.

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
            
            # Extract features from EfficientNet-B3 stages
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            eff_stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_eff):
                x = layer(x)
                if i in target_indices:
                    eff_stage_features.append(x)
            
            if not eff_stage_features:
                eff_stage_features = [x]
            
            # Pool EfficientNet stage features to 1D
            eff_pooled = [adaptive_pool_flatten(f) for f in eff_stage_features]
            eff_dims = [f.shape[1] for f in eff_pooled]
            
            # Extract features from RegNet-Y-400MF
            # The TorchVision wrapper returns the output of the features module (before head)
            # For RegNet, this is a 4D tensor.
            regnet_out = self.backbone_regnet(dummy)
            regnet_pooled = adaptive_pool_flatten(regnet_out)
            regnet_dim = regnet_pooled.shape[1]
            
            # Combine all feature dimensions for the fusion head
            # We have 4 features from EfficientNet and 1 from RegNet
            all_dims = eff_dims + [regnet_dim]
            
            # Build Fusion Head
            # Common output dimension for the fusion
            out_dim = 512
            
            self.fusion_head = DualBackboneCrossAttentionFusion(
                input_dims=all_dims,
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
        
        # Extract multi-scale features from EfficientNet
        eff_stage_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_eff):
            h = layer(h)
            if i in target_indices:
                eff_stage_features.append(h)
        
        if not eff_stage_features:
            eff_stage_features = [h]
            
        # Pool EfficientNet features
        eff_pooled = [adaptive_pool_flatten(f) for f in eff_stage_features]
        
        # Extract features from RegNet
        regnet_out = self.backbone_regnet(x)
        regnet_pooled = adaptive_pool_flatten(regnet_out)
        
        # Combine all features
        all_features = eff_pooled + [regnet_pooled]
        
        if is_probing:
            return all_features[-1] # Just return one for probing if needed, though we don't use it
        
        # Fuse using Cross-Attention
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