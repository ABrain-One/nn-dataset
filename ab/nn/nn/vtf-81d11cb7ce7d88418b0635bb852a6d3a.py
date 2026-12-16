import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import gc
import math

# -------------------------------------------------
# Helper: TorchVision Wrapper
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
# Architecture: FPN with Learnable Spatial Gating
# -------------------------------------------------

class SpatialGatingFPN(nn.Module):
    """
    Feature Pyramid Network with Learnable Spatial Gates.
    - Takes multi-scale features.
    - Projects to a common channel dimension.
    - Upsamples and fuses via addition (standard FPN).
    - Applies a learnable spatial gate (sigmoid) to the fused map.
    - Pools and classifies.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_stages = len(input_dims)
        self.input_dims = input_dims
        self.out_dim = out_dim

        # 1x1 Projections to align channels
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
        
        # Learnable spatial gate (initialized to 0 -> sigmoid(0)=0.5)
        # Shape: (1, out_dim, 1, 1)
        self.gate = nn.Parameter(torch.zeros(1, out_dim, 1, 1))

        # Classification Head
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.BatchNorm1d(out_dim // 2),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C, H, W)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        # Target spatial size: use the largest input map size
        max_h = max(fm.shape[2] for fm in feature_maps)
        max_w = max(fm.shape[3] for fm in feature_maps)
        
        fused = torch.zeros(feature_maps[0].shape[0], self.out_dim, max_h, max_w, device=feature_maps[0].device, dtype=feature_maps[0].dtype)
        
        for i, fm in enumerate(feature_maps):
            # Resize to target spatial dimensions
            if fm.shape[2] != max_h or fm.shape[3] != max_w:
                fm = F.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
            
            # Project to common channels
            proj = self.projectors[i](fm)
            
            # Add to fused map
            fused = fused + proj
        
        # Apply spatial gating
        gate_weights = torch.sigmoid(self.gate)
        fused = fused * gate_weights
        
        # Global Average Pooling
        pooled = F.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        
        return self.head(pooled)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # Primary: EfficientNet-B3 (Multi-scale)
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1])
        
        # Secondary: RegNet-Y-400MF (Global features)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # Infer dimensions and build head
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        
        # Freeze pretrained backbones to preserve features and reduce optimization instability
        for p in self.backbone_a.parameters():
            p.requires_grad = False
        for p in self.backbone_b.parameters():
            p.requires_grad = False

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
            stage_features = []
            x = dummy
            # EfficientNet-B3 has 8 blocks. Indices: 0-7
            # We select intermediate and final stages
            target_indices = [2, 5, 7]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            # Extract global features from RegNet-Y-400MF
            f_b = self.backbone_b(dummy)
            
            if f_b.dim() == 4:
                stage_features.append(f_b)
            else:
                b, c = f_b.shape
                stage_features.append(f_b.view(b, c, 1, 1))
            
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            out_dim = 256
            
            self.fusion_head = SpatialGatingFPN(
                input_dims=dims,
                out_dim=out_dim,
                num_classes=num_classes,
                dropout_prob=dropout_prob
            ).to(self.device)
            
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
        
        # Extract multi-scale features from Backbone A (EfficientNet B3)
        stage_features = []
        h = x
        target_indices = [2, 5, 7]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        # Extract global features from Backbone B (RegNet-Y-400MF)
        f_b = self.backbone_b(x)
        
        if f_b.dim() == 4:
            stage_features.append(f_b)
        else:
            b, c = f_b.shape
            stage_features.append(f_b.view(b, c, 1, 1))
            
        if is_probing:
            return adaptive_pool_flatten(stage_features[-1])
        
        # Fuse using FPN with Spatial Gating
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