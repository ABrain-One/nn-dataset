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
# New Architecture Components: Hybrid Spatial-Channel Fusion
# -------------------------------------------------

class SpatialChannelFusion(nn.Module):
    """
    Fuses multi-scale features by:
    1. Upsampling all feature maps to the highest resolution (Stage 1).
    2. Projecting them to a common width.
    3. Applying SE (Squeeze-and-Excitation) channel attention to each branch.
    4. Concatenating them and fusing with a 3x3 convolution.
    5. Pooling to a vector and classifying.
    
    This preserves spatial structure (crucial for CIFAR-10) while leveraging
    cross-scale semantic information.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension (out_dim // 2)
        proj_dim = out_dim // 2
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, proj_dim, kernel_size=1, bias=False))
        
        # SE Block for each branch
        self.se_blocks = nn.ModuleList()
        for _ in range(self.num_inputs):
            self.se_blocks.append(SEBlock(proj_dim, reduction=4))
        
        # Fusion Conv: (B, num_inputs * proj_dim, H, W) -> (B, out_dim, H, W)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(self.num_inputs * proj_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU()
        )
        
        # Pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        # Target size is the largest spatial dimension (Stage 1)
        H = feature_maps[0].shape[2]
        W = feature_maps[0].shape[3]
        
        processed_maps = []
        for i, fm in enumerate(feature_maps):
            # Resize to target (H, W)
            if fm.shape[2] != H or fm.shape[3] != W:
                fm = nn.functional.interpolate(fm, size=(H, W), mode='bilinear', align_corners=False)
            
            # Project
            proj = self.projectors[i](fm)
            
            # SE Attention
            attended = self.se_blocks[i](proj)
            
            processed_maps.append(attended)
        
        # Concatenate: (B, N * proj_dim, H, W)
        fused_map = torch.cat(processed_maps, dim=1)
        
        # Fuse
        fused_map = self.fusion_conv(fused_map)
        
        # Pool
        pooled = self.pool(fused_map).flatten(1)  # (B, out_dim)
        
        return self.classifier(pooled)

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block.
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.size()
        y = self.avg_pool(x).view(B, C)
        y = self.fc(y).view(B, C, 1, 1)
        return x * y

# -------------------------------------------------
# Net (Multi-Scale Hybrid Fusion Architecture)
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
        
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1]) # Remove head
        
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
            
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            # Get dimensions
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            out_dim = 512
            
            self.fusion_head = SpatialChannelFusion(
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
        
        # Extract multi-scale features
        stage_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        if is_probing:
            return adaptive_pool_flatten(stage_features[-1])
        
        # Fuse using Hybrid Head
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