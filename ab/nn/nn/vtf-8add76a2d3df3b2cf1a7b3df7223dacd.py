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
    Fuses multi-scale features from EfficientNet-B3 with a global feature from MobileNetV2.
    Uses learned gating to weight the contribution of each scale, improving robustness
    and allowing the network to adaptively select relevant spatial resolutions.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
        
        # Gating mechanism: Learn a scalar weight for each scale
        # Input to gate is the mean-pooled projected features of all scales
        gate_input_dim = out_dim * self.num_inputs
        self.gate = nn.Sequential(
            nn.Linear(gate_input_dim, gate_input_dim // 2),
            nn.GELU(),
            nn.Linear(gate_input_dim // 2, self.num_inputs),
            nn.Softplus()  # Positive weights
        )
        
        # Pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_prob)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        B = feature_maps[0].shape[0]
        H = feature_maps[0].shape[2]
        W = feature_maps[0].shape[3]
        
        projected_maps = []
        pooled_features = []
        
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions (use the first map's size as reference)
            if fm.shape[2] != H or fm.shape[3] != W:
                fm = nn.functional.interpolate(fm, size=(H, W), mode='bilinear', align_corners=False)
            
            # Project to common channels
            proj = self.projectors[i](fm)
            projected_maps.append(proj)
            
            # Pool for gating signal
            pooled = self.pool(proj).flatten(1)
            pooled_features.append(pooled)
        
        # Concatenate pooled features to form gate input
        gate_input = torch.cat(pooled_features, dim=1)
        
        # Compute gate weights
        weights = self.gate(gate_input)  # (B, num_inputs)
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)  # Normalize
        
        # Weighted sum of projected maps
        fused_maps = []
        for i, proj in enumerate(projected_maps):
            weight = weights[:, i].view(B, 1, 1, 1)
            fused_maps.append(proj * weight)
        
        fused = torch.stack(fused_maps, dim=0).sum(dim=0)  # (B, out_dim, H, W)
        
        # Global Average Pooling
        pooled = self.pool(fused).flatten(1)  # (B, out_dim)
        
        pooled = self.dropout(pooled)
        
        return self.classifier(pooled)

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
        # Primary: EfficientNet-B3 for multi-scale features
        # Secondary: MobileNetV2 for complementary global features
        
        self.backbone_eff = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_eff = nn.Sequential(*list(self.backbone_eff.children())[:-1]) # Remove head
        
        self.backbone_mob = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # We will extract features from specific stages of EfficientNet-B3
        # and the final feature map from MobileNetV2.
        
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
            # Stage 1 ends at index 4, Stage 2 at 8, Stage 3 at 15, Stage 4 at 22
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_eff):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            # Get EfficientNet stage dimensions
            eff_dims = [f.shape[1] for f in stage_features]
            
            # Get MobileNetV2 feature dimension
            mob_feat = self.backbone_mob(dummy)
            if mob_feat.dim() == 4:
                mob_dim = mob_feat.shape[1]
            else:
                mob_dim = 1280 # Fallback for MobileNetV2
            
            # Combine all input dimensions: EfficientNet stages + MobileNetV2
            all_dims = eff_dims + [mob_dim]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            out_dim = 256
            
            self.fusion_head = GatedFusionHead(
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
        stage_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_eff):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        # Extract global feature from MobileNetV2
        mob_feat = self.backbone_mob(x)
        if mob_feat.dim() == 2:
            # If flattened, reshape to 4D for consistency (1x1 spatial)
            mob_feat = mob_feat.unsqueeze(-1).unsqueeze(-1)
        elif mob_feat.dim() == 3:
            # If (B, L, C), reshape to (B, C, 1, 1)
            mob_feat = mob_feat.permute(0, 2, 1).unsqueeze(-1)
            
        # Combine all features
        all_features = stage_features + [mob_feat]
        
        if is_probing:
            # Return a dummy tensor for probing
            return adaptive_pool_flatten(all_features[-1])
        
        # Fuse using Gated Fusion Head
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