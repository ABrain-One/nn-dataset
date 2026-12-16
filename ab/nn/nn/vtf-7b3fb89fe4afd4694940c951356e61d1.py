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
# New Architecture Components: Multi-Scale FPN with Attention
# -------------------------------------------------

class AttentionFusionBlock(nn.Module):
    """
    Fuses features from multiple scales using cross-attention.
    Each scale's feature is projected to a common dimension and used as a token.
    """
    def __init__(self, input_dims, common_dim=256, num_heads=4, dropout=0.2):
        super().__init__()
        self.num_scales = len(input_dims)
        
        # Project each scale's feature to common_dim
        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_in, common_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for dim_in in input_dims
        ])
        
        # Learnable positional embeddings for each scale
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_scales, common_dim))
        
        # Multi-head self-attention over the sequence of scale tokens
        self.attn = nn.MultiheadAttention(common_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(common_dim)
        
        # FFN
        self.mlp = nn.Sequential(
            nn.Linear(common_dim, common_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(common_dim * 4, common_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(common_dim)
        
        # Final pooling: mean over the sequence of scale tokens
        self.classifier_proj = nn.Linear(common_dim * self.num_scales, common_dim)

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, D_i)
        Returns: (B, common_dim)
        """
        B = features_list[0].shape[0]
        
        # Project each scale
        projected = [self.projectors[i](features_list[i]) for i in range(self.num_scales)]
        
        # Stack to (B, N, D)
        x = torch.stack(projected, dim=1)
        
        # Add positional embeddings
        x = x + self.pos_embed
        
        # Self-Attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # FFN
        x = x + self.mlp(self.norm2(x))
        
        # Flatten and project
        x_flat = x.flatten(1)
        return self.classifier_proj(x_flat)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]
        
        # --- Backbones ---
        # We use a single strong backbone (EfficientNet-B3) but extract features from multiple stages.
        # This is a multi-scale approach: instead of just the final pooled feature,
        # we take features from different depths (stages) of the backbone.
        
        # EfficientNet-B3 has stages that output feature maps at different resolutions.
        # We will modify the backbone to return intermediate features.
        # To do this, we use the 'split' capability or manually hook into the stages.
        # Since TorchVision wrapper doesn't easily support multi-output by default in the simple wrapper,
        # we will build a custom wrapper that returns features from specific layers.
        
        self.backbone = self._build_multi_scale_backbone(device)
        
        # The backbone returns a list of feature maps from different stages.
        # We will pool them and fuse them.
        
        # We need to know the dimensions of these features to build the fusion head.
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def _build_multi_scale_backbone(self, device):
        """
        Builds an EfficientNet-B3 backbone that returns features from multiple stages.
        We use the 'features' attribute of EfficientNet which is a Sequential of stages.
        """
        model = torchvision.models.efficientnet_b3(weights="DEFAULT")
        
        # Unwrap the model to access the 'features' attribute
        # EfficientNet structure:
        # features: Sequential
        #   0: ConvBNActivation (stem)
        #   1: InvertedResiduals (Stage 1)
        #   2: InvertedResiduals (Stage 2)
        #   3: InvertedResiduals (Stage 3)
        #   4: InvertedResiduals (Stage 4)
        #   5: InvertedResiduals (Stage 5)
        #   6: ConvBNActivation (final)
        
        # We will create a module that runs the model up to specific stages and returns the outputs.
        # Stages to extract:
        # - After Stage 3 (index 3 in features, output res 1/8)
        # - After Stage 4 (index 4 in features, output res 1/16)
        # - After Stage 5 (index 5 in features, output res 1/32)
        # - After Stage 6 (index 6 in features, output res 1/32, final conv)
        
        # To keep it simple and robust, we will just take the outputs of the last 4 blocks of the 'features' sequential.
        # Let's define a custom module.
        
        class MultiScaleEfficientNet(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
                # We will manually run the sequential layers and collect outputs at specific indices.
                # Indices: 3, 4, 5, 6 (0-indexed in the features sequential)
                self.extract_indices = [3, 4, 5, 6]
                
            def forward(self, x):
                x = self.model.features[0](x) # Stem
                outs = []
                for i, layer in enumerate(self.model.features[1:], start=1):
                    x = layer(x)
                    if i in self.extract_indices:
                        outs.append(x)
                return outs
        
        return MultiScaleEfficientNet(model).to(device)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe dimensions
            features_list = self.backbone(dummy)
            dims = []
            for feat in features_list:
                pooled = adaptive_pool_flatten(feat)
                dims.append(pooled.shape[1])
            
            # Build Fusion Head
            self.fusion_head = AttentionFusionBlock(
                input_dims=dims,
                common_dim=256,
                num_heads=4,
                dropout=dropout_prob
            )
            
            self.classifier = nn.Sequential(
                nn.Linear(256, num_classes)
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
        features_list = self.backbone(x)
        
        # Pool each feature
        pooled_features = [adaptive_pool_flatten(f) for f in features_list]
        
        if is_probing:
            return torch.cat(pooled_features, dim=1)
        
        # Fuse via Attention
        fused = self.fusion_head(pooled_features)
        
        return self.classifier(fused)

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