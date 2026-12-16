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
# New Architecture Components: Cross-Backbone Multi-Scale Fusion
# -------------------------------------------------

class CrossBackboneFusion(nn.Module):
    """
    Takes a list of feature maps from different stages of EfficientNet-B3 and a final feature map from RegNet-Y-400MF.
    1. Projects all to a common dimension (out_dim).
    2. Applies SE-like channel attention to each.
    3. Fuses via concatenation (preserving distinct spatial/semantic info) followed by a 1x1 conv to reduce dimension.
    4. Pools and classifies with a deep head.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Projectors to common dimension
        self.projectors = nn.ModuleList()
        self.attentions = nn.ModuleList()
        
        for dim in input_dims:
            # 1x1 Conv + BN + GELU
            self.projectors.append(nn.Sequential(
                nn.Conv2d(dim, out_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_dim),
                nn.GELU()
            ))
            # SE Channel Attention
            mid = max(out_dim // 16, 8)
            self.attentions.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(out_dim, mid),
                nn.GELU(),
                nn.Linear(mid, out_dim),
                nn.Sigmoid()
            ))
        
        # Fusion: Concatenate all (B, N*out_dim, H, W) -> 1x1 Conv to (B, out_dim, H, W)
        # This allows the network to learn complex interactions between scales and backbones
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_dim * self.num_inputs, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU()
        )
        
        # Classifier Head
        # Deep head to leverage the rich fused features
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.BatchNorm1d(out_dim),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        B = feature_maps[0].shape[0]
        # Use the largest spatial dimension as the target for alignment
        max_h = max(fm.shape[2] for fm in feature_maps)
        max_w = max(fm.shape[3] for fm in feature_maps)
        
        processed_maps = []
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions (largest)
            if fm.shape[2] != max_h or fm.shape[3] != max_w:
                fm = nn.functional.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
            
            # Project to common channels
            proj = self.projectors[i](fm)
            
            # Apply channel attention
            # proj: (B, C, H, W)
            b, c, h, w = proj.shape
            attn = self.attentions[i](proj).view(b, c, 1, 1)
            attended = proj * attn
            
            processed_maps.append(attended)
        
        # Concatenate along channel dimension: (B, N*C, H, W)
        fused = torch.cat(processed_maps, dim=1)
        
        # Fuse via 1x1 conv: (B, C, H, W)
        fused = self.fusion_conv(fused)
        
        # Global Average Pooling
        pooled = nn.functional.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        
        return self.classifier(pooled)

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
        # 1. EfficientNet B3 (Primary)
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1]) # Remove head
        
        # 2. RegNet-Y-400MF (Secondary, different inductive bias)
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
            
            # Extract features from specific stages of EfficientNet B3
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            # Extract final feature from RegNet-Y-400MF
            # TorchVision wrapper returns the output of the features block (before head)
            # RegNet-Y-400MF features output is a 4D tensor
            f_b = self.backbone_b(dummy)
            if f_b.dim() == 2:
                # If it's already flattened (shouldn't be for RegNet features, but safe check)
                f_b = f_b.unsqueeze(-1).unsqueeze(-1)
            stage_features.append(f_b)
            
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Common output dimension
            out_dim = 256
            
            self.fusion_head = CrossBackboneFusion(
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
        
        # Extract multi-scale features from EfficientNet B3
        stage_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        # Extract features from RegNet-Y-400MF
        f_b = self.backbone_b(x)
        if f_b.dim() == 2:
            f_b = f_b.unsqueeze(-1).unsqueeze(-1)
        stage_features.append(f_b)
        
        if is_probing:
            # Return a dummy tensor for probing
            return adaptive_pool_flatten(stage_features[-1])
        
        # Fuse using Cross-Backbone Feature Pyramid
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